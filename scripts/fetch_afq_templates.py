#!/usr/bin/env python
"""Pre-fetch the pyAFQ bundle templates and SynthSeg2 model that QSIRecon's workflows use.

pyAFQ downloads its templates from figshare into ``$AFQ_HOME`` (``~/AFQ_data`` by default)
the first time a bundle dictionary needs them, and the SynthSeg2 model the first time it has to
segment an anatomical image that came without tissue probability maps. Caching them in the Docker
image keeps that network access out of every run and out of CI.

The files are downloaded with a plain ``urllib`` request rather than through DIPY's fetcher.
DIPY 1.12 sends browser-like headers to figshare, which answers them with a bot-check page
instead of the file, and pyAFQ does not verify checksums, so the page would be cached as a
corrupt template. Each download is checked to start with the magic bytes of its file type
before it is written, and the ORG-800 atlas files and the SynthSeg2 model are also compared with
pyAFQ's checksums.
"""

import argparse
import functools
import hashlib
import logging
import os
import os.path as op
import time
import urllib.parse
import urllib.request
import zipfile

import dipy.data.fetcher as dipy_fetcher
import nibabel as nb
import numpy as np

# First bytes of each file type that pyAFQ's files come in (a .trx file is a zip archive, and an
# .onnx file is a protobuf message that starts with the tag of its version field)
MAGIC = {
    '.gz': b'\x1f\x8b',
    '.npy': b'\x93NUMPY',
    '.onnx': b'\x08',
    '.trx': b'PK\x03\x04',
}
N_ATTEMPTS = 5
LOGGER = logging.getLogger('fetch_afq_templates')


def _has_magic(fname, data):
    """Check that ``data`` starts with the magic bytes expected from ``fname``'s extension."""
    return data.startswith(MAGIC[op.splitext(fname)[1]])


def _download(fname, url, md5s, **kwargs):
    """Download ``url`` to ``fname`` with a plain client, retrying until the data is valid.

    Replaces ``dipy.data.fetcher._get_file_data`` while the pyAFQ fetchers run, so pyAFQ's
    own file lists decide what is downloaded. ``md5s`` maps file names to checksums; files that
    are not in it are only checked for their file type. Extra keyword arguments from DIPY are
    ignored.
    """
    md5 = md5s.get(op.basename(fname))
    if urllib.parse.urlsplit(url).scheme != 'https':
        raise ValueError(f'Refusing to download {url}: only https URLs are expected')

    for attempt in range(1, N_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
                data = response.read()
        except OSError as err:
            LOGGER.warning(f'Attempt {attempt} for {url} failed: {err}')
        else:
            if _has_magic(fname, data) and (
                md5 is None or hashlib.md5(data, usedforsecurity=False).hexdigest() == md5
            ):
                with open(fname, 'wb') as fobj:
                    fobj.write(data)

                return

            LOGGER.warning(f'Attempt {attempt} for {url} did not return the data of {fname}')

        time.sleep(2**attempt)

    raise RuntimeError(f'Could not download {url} after {N_ATTEMPTS} attempts')


def _compress_trx(path):
    """Rewrite a .trx file with compression, if it is not compressed yet.

    trx-python memory-maps an uncompressed .trx file in place with write access, even to read
    it. That fails in an Apptainer image, which is read-only. A compressed file is extracted to
    a temporary directory instead.
    """
    with zipfile.ZipFile(path) as src:
        if any(info.compress_type != zipfile.ZIP_STORED for info in src.infolist()):
            return

        tmp_path = f'{path}.tmp'
        with zipfile.ZipFile(tmp_path, 'w', zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                dst.writestr(info.filename, src.read(info))

    os.replace(tmp_path, path)


def fetch_all():
    """Fetch the templates behind pyAFQ's default, SLF and callosal bundle dictionaries.

    The ORG-800 atlas is not needed to build the default dictionary, but recognizing its
    Vertical Occipital bundles loads it.
    """
    import AFQ.data.fetch as afd

    if not hasattr(dipy_fetcher, '_get_file_data'):
        raise RuntimeError('dipy.data.fetcher has no _get_file_data to replace')

    # Only the ORG-800 checksums are used. pyAFQ 3.4 lists those of ``fetch_templates`` in a
    # different order than the files.
    md5s = dict(zip(afd.org800_fnames, afd.org800_md5_hashes, strict=True))
    dipy_fetcher._get_file_data = functools.partial(_download, md5s=md5s)
    folders = {}
    for fetcher in (
        afd.fetch_templates,
        afd.fetch_callosum_templates,
        afd.fetch_or_templates,
        afd.fetch_slf_templates,
        afd.fetch_org800_templates,
    ):
        LOGGER.info(f'Running {fetcher.__name__}')
        files, folder = fetcher()
        folders[folder] = sorted(files)

    return folders


def fetch_synthseg():
    """Fetch the SynthSeg2 model that pyAFQ uses to estimate tissue probability maps.

    pyAFQ's own fetcher also downloads the cortical parcellation and hypothalamus models, which
    QSIRecon does not use, so only the whole-brain model is downloaded here.
    """
    import AFQ.data.fetch as afd

    index = afd.synthseg_fnames.index('synthseg2.onnx')
    # The folder is the one that AFQ.nn.synthseg looks in
    path = op.join(afd.afq_home, 'synthseg_onnx', afd.synthseg_fnames[index])
    os.makedirs(op.dirname(path), exist_ok=True)
    _download(
        path,
        afd.baseurl + afd.synthseg_remote_fnames[index],
        md5s=dict(zip(afd.synthseg_fnames, afd.synthseg_md5_hashes, strict=True)),
    )
    LOGGER.info(f'{path} is in place')


def check_all(folders):
    """Make sure every expected file is present and readable, and compress the .trx files."""
    n_files = 0
    for folder, fnames in folders.items():
        for fname in fnames:
            path = op.join(folder, fname)
            with open(path, 'rb') as fobj:
                if not _has_magic(fname, fobj.read(8)):
                    raise RuntimeError(f'{path} is corrupt. Delete it and run this script again.')

            if fname.endswith('.trx'):
                _compress_trx(path)
            elif fname.endswith('.npy'):
                np.load(path)
            elif nb.load(path).ndim < 3:
                raise RuntimeError(f'{path} is not a 3D image')

            n_files += 1

        LOGGER.info(f'{folder}: {len(fnames)} files')

    LOGGER.info(f'{n_files} template files are in place')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Pre-cache the pyAFQ templates and SynthSeg2 model that QSIRecon needs',
    )
    parser.add_argument(
        '--afq-dir',
        type=os.path.abspath,
        help=(
            'Directory to save the files in. '
            'If not provided, they will be saved to `$AFQ_HOME` or `${HOME}/AFQ_data`.'
        ),
    )
    opts = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')

    if opts.afq_dir is not None:
        os.environ['AFQ_HOME'] = opts.afq_dir

    check_all(fetch_all())
    fetch_synthseg()
