#!/usr/bin/env python
"""Pre-fetch the pyAFQ bundle templates and SynthSeg2 model that QSIRecon's workflows use.

pyAFQ downloads its templates from figshare into ``$AFQ_HOME`` (``~/AFQ_data`` by default)
the first time a bundle dictionary needs them, and the SynthSeg2 model the first time it has to
segment an anatomical image that came without tissue probability maps. Caching them in the Docker
image keeps that network access out of every run and out of CI.

The files are downloaded with a plain ``urllib`` request rather than through DIPY's fetcher.
DIPY 1.12 sends browser-like headers to figshare, which answers them with a bot-check page
instead of the file, and pyAFQ does not verify checksums, so the page would be cached as a
corrupt ``.nii.gz``. Each template is checked to be gzip data, and the model is checked against
pyAFQ's checksum, before it is written.
"""

import argparse
import hashlib
import logging
import os
import os.path as op
import time
import urllib.parse
import urllib.request

import dipy.data.fetcher as dipy_fetcher
import nibabel as nb

GZIP_MAGIC = b'\x1f\x8b'
N_ATTEMPTS = 5
LOGGER = logging.getLogger('fetch_afq_templates')


def _is_gzip(data):
    """Check that ``data`` starts like a gzip file."""
    return data[:2] == GZIP_MAGIC


def _download(fname, url, is_valid=_is_gzip, **kwargs):
    """Download ``url`` to ``fname`` with a plain client, retrying until the data is valid.

    Replaces ``dipy.data.fetcher._get_file_data`` while the pyAFQ fetchers run, so pyAFQ's
    own file lists decide what is downloaded. Extra keyword arguments from DIPY are ignored.
    """
    if urllib.parse.urlsplit(url).scheme != 'https':
        raise ValueError(f'Refusing to download {url}: only https URLs are expected')

    for attempt in range(1, N_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
                data = response.read()
        except OSError as err:
            LOGGER.warning(f'Attempt {attempt} for {url} failed: {err}')
        else:
            if is_valid(data):
                with open(fname, 'wb') as fobj:
                    fobj.write(data)

                return

            LOGGER.warning(f'Attempt {attempt} for {url} did not return the expected file')

        time.sleep(2**attempt)

    raise RuntimeError(f'Could not download {url} after {N_ATTEMPTS} attempts')


def fetch_all():
    """Fetch the templates behind pyAFQ's default, SLF and callosal bundle dictionaries."""
    import AFQ.data.fetch as afd

    if not hasattr(dipy_fetcher, '_get_file_data'):
        raise RuntimeError('dipy.data.fetcher has no _get_file_data to replace')

    dipy_fetcher._get_file_data = _download
    folders = {}
    for fetcher in (
        afd.fetch_templates,
        afd.fetch_callosum_templates,
        afd.fetch_or_templates,
        afd.fetch_slf_templates,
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
    md5 = afd.synthseg_md5_hashes[index]
    # The folder is the one that AFQ.nn.synthseg looks in
    path = op.join(afd.afq_home, 'synthseg_onnx', afd.synthseg_fnames[index])
    os.makedirs(op.dirname(path), exist_ok=True)
    _download(
        path,
        afd.baseurl + afd.synthseg_remote_fnames[index],
        is_valid=lambda data: hashlib.md5(data, usedforsecurity=False).hexdigest() == md5,
    )
    LOGGER.info(f'{path} is in place')


def check_all(folders):
    """Make sure every expected file is present and is a readable NIfTI image."""
    n_files = 0
    for folder, fnames in folders.items():
        for fname in fnames:
            path = op.join(folder, fname)
            with open(path, 'rb') as fobj:
                if fobj.read(2) != GZIP_MAGIC:
                    raise RuntimeError(f'{path} is not a gzip file')

            if nb.load(path).ndim < 3:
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
