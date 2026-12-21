"""Tests for the BIDS entity order of QSIRecon's output names."""

import nibabel as nb
import numpy as np
from bids.layout import BIDSLayout

from qsirecon import config
from qsirecon.interfaces.bids import DerivativesDataSink, get_recon_output_name

# QSIPrep keeps rec- and dir- in an output name when the series of an output share them,
# as with --separate-all-dwis or --distortion-group-merge none.
SOURCE_NAME = 'sub-01_ses-1_acq-multi_rec-mag_dir-AP_run-1_space-ACPC_desc-preproc_dwi.nii.gz'
EXPECTED_PREFIX = 'sub-01_ses-1_acq-multi_rec-mag_dir-AP_run-1_space-ACPC'


def _source_file(tmp_path):
    source_file = tmp_path / 'in' / 'sub-01' / 'ses-1' / 'dwi' / SOURCE_NAME
    source_file.parent.mkdir(parents=True, exist_ok=True)
    source_file.touch()
    return source_file


def test_datasink_orders_rec_before_dir(tmp_path):
    """Scalar maps keep the BIDS order of rec- and dir- from the source file."""
    in_file = tmp_path / 'fa.nii.gz'
    nb.Nifti1Image(np.zeros((2, 2, 2), dtype='float32'), np.eye(4)).to_filename(in_file)

    result = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        dismiss_entities=['desc'],
        datatype='dwi',
        suffix='dwimap',
        extension='nii.gz',
        in_file=str(in_file),
        source_file=str(_source_file(tmp_path)),
        model='dki',
        param='fa',
    ).run(cwd=str(tmp_path))

    name = result.outputs.out_file.replace('\\', '/').rsplit('/', 1)[-1]
    assert name == f'{EXPECTED_PREFIX}_model-dki_param-fa_dwimap.nii.gz'


def test_recon_output_name_orders_rec_before_dir(tmp_path, monkeypatch):
    """Tables named with get_recon_output_name follow the same order."""
    bids_dir = tmp_path / 'layout'
    bids_dir.mkdir()
    layout = BIDSLayout(bids_dir, validate=False, config=['bids', 'derivatives'])
    monkeypatch.setattr(config.execution, 'layout', layout)

    out_name = get_recon_output_name(
        base_dir=str(tmp_path / 'out'),
        source_file=str(_source_file(tmp_path)),
        derivative_file=str(tmp_path / 'stats.tsv'),
        output_bids_entities={'suffix': 'scalarstats', 'seg': 'AAL116'},
        dismiss_entities=['desc'],
    )
    assert out_name.replace('\\', '/').endswith(f'/{EXPECTED_PREFIX}_seg-AAL116_scalarstats.tsv')
