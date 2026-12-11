#!/usr/bin/env python
"""Pre-fetch the TractSeg weights that QSIRecon's TractSeg action can use.

TractSeg downloads the weights of each pretrained network from Zenodo the first time it needs
them, into ``$TRACTSEG_WEIGHTS_DIR`` (``~/.tractseg`` by default). Caching them in the Docker
image keeps that network access out of every run and out of CI, and lets the image run
read-only.

Only the networks QSIRecon supports are fetched: bundle segmentation (TractQuerier+ and XTRACT
definitions), bundle end segmentation, and the four networks for tract orientation maps (TOMs).
Each file is checked against Zenodo's MD5 checksum.
"""

import argparse
import hashlib
import os
import os.path as op
import time
import urllib.request

# File names TractSeg 2.10 looks for (tractseg.libs.utils.download_pretrained_weights),
# with the Zenodo file each one is downloaded from and its MD5 checksum.
# TractSeg loads the TOM weights from ~/.tractseg rather than $TRACTSEG_WEIGHTS_DIR;
# QSIRecon's TractSeg interface points it at $TRACTSEG_WEIGHTS_DIR.
WEIGHTS = {
    'pretrained_weights_tract_segmentation_v3.npz': (
        'https://zenodo.org/records/3518348/files/best_weights_ep220.npz?download=1',
        '78a5a4b2ccde3f1304c8a08c19ee572b',
    ),
    'pretrained_weights_endings_segmentation_v4.npz': (
        'https://zenodo.org/records/3518331/files/best_weights_ep143.npz?download=1',
        'd135ca590b0f36244ac9607c3dd367ab',
    ),
    'pretrained_weights_tract_segmentation_xtract_v1.npz': (
        'https://zenodo.org/records/3634539/files/best_weights_ep266.npz?download=1',
        '5dd5cf8f2ce70f55a59f60a616c77599',
    ),
    'pretrained_weights_peak_regression_part1_v2.npz': (
        'https://zenodo.org/records/3239216/files/best_weights_ep62.npz?download=1',
        'f5a9640e5f771d323ca745268ffb3c27',
    ),
    'pretrained_weights_peak_regression_part2_v2.npz': (
        'https://zenodo.org/records/3239220/files/best_weights_ep130.npz?download=1',
        'cceabf5a81dace38e46458b3d20a862c',
    ),
    'pretrained_weights_peak_regression_part3_v2.npz': (
        'https://zenodo.org/records/3239221/files/best_weights_ep91.npz?download=1',
        'b84af54276d0d9dcb5e749497e314657',
    ),
    'pretrained_weights_peak_regression_part4_v2.npz': (
        'https://zenodo.org/records/3239222/files/best_weights_ep148.npz?download=1',
        'be48365a999a44b51e77bca0a78261a1',
    ),
}
N_ATTEMPTS = 5


def md5sum(path):
    digest = hashlib.md5()  # noqa: S324 (Zenodo publishes MD5 checksums)
    with open(path, 'rb') as fobj:
        for chunk in iter(lambda: fobj.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url, md5, out_file):
    """Download url to out_file, retrying until the file matches md5."""
    tmp_file = f'{out_file}.part'
    for attempt in range(1, N_ATTEMPTS + 1):
        try:
            with (
                urllib.request.urlopen(url, timeout=600) as response,  # noqa: S310
                open(tmp_file, 'wb') as out,
            ):
                out.writelines(iter(lambda: response.read(1 << 20), b''))

            if md5sum(tmp_file) == md5:
                os.replace(tmp_file, out_file)
                return

            print(f'Checksum mismatch for {url} (attempt {attempt})')
        except OSError as err:
            print(f'Failed to download {url} (attempt {attempt}): {err}')

        time.sleep(10 * attempt)

    raise RuntimeError(f'Could not download {url} with MD5 {md5}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--weights-dir',
        default=os.environ.get('TRACTSEG_WEIGHTS_DIR', op.expanduser('~/.tractseg')),
        help='where to put the weights (default: $TRACTSEG_WEIGHTS_DIR or ~/.tractseg)',
    )
    args = parser.parse_args()

    os.makedirs(args.weights_dir, exist_ok=True)
    for name, (url, md5) in WEIGHTS.items():
        out_file = op.join(args.weights_dir, name)
        if op.exists(out_file) and md5sum(out_file) == md5:
            print(f'{name} is already cached')
            continue

        print(f'Downloading {name}')
        fetch(url, md5, out_file)


if __name__ == '__main__':
    main()
