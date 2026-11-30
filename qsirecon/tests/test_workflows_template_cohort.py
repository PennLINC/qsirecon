"""Template-space scalar maps in a template with cohorts are named with a cohort entity.

The template_map workflow's handling of cohorts is tested with the rest of its fan-out in
``test_workflows_scalar_mapping.py``.
"""

import nibabel as nb
import numpy as np
import pytest

from qsirecon.interfaces.bids import DerivativesDataSink
from qsirecon.utils.spaces import split_template_label

DWI_NAME = 'sub-01_ses-1_space-ACPC_desc-preproc_dwi.nii.gz'


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('MNIInfant+2', ('MNIInfant', '2')),
        ('MNI152NLin2009cAsym', ('MNI152NLin2009cAsym', None)),
    ],
)
def test_split_template_label(name, expected):
    assert split_template_label(name) == expected


def test_cohort_scalar_filename(tmp_path):
    """The space and cohort entities give a valid BIDS name for an infant template."""
    in_file = tmp_path / 'fa.nii.gz'
    nb.Nifti1Image(np.zeros((2, 2, 2), dtype='float32'), np.eye(4)).to_filename(in_file)
    source_file = tmp_path / 'in' / 'sub-01' / 'ses-1' / 'dwi' / DWI_NAME
    source_file.parent.mkdir(parents=True)
    source_file.touch()

    result = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        dismiss_entities=['desc', 'res'],
        datatype='dwi',
        suffix='dwimap',
        extension='nii.gz',
        in_file=str(in_file),
        source_file=str(source_file),
        space='MNIInfant',
        cohort='1',
        model='dki',
        param='fa',
    ).run(cwd=str(tmp_path))
    name = result.outputs.out_file.replace('\\', '/').rsplit('/', 1)[-1]
    assert name == 'sub-01_ses-1_space-MNIInfant_cohort-1_model-dki_param-fa_dwimap.nii.gz'
