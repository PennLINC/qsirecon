"""Template-space scalar maps in a template with cohorts are named with a cohort entity."""

import nibabel as nb
import numpy as np
import pytest
from nipype.interfaces.base import isdefined

from qsirecon import config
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


def _build(monkeypatch, tmp_path, template_output_space, output_space):
    from qsirecon.workflows.recon.scalar_mapping import init_scalar_to_template_wf

    monkeypatch.setattr(config.workflow, 'output_spaces', [output_space])
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path)
    inputs_dict = {
        'dwi_file': DWI_NAME,
        'has_qsiprep_anat': True,
        'has_qsiprep_anat_transforms': True,
        'template_output_space': template_output_space,
    }
    return init_scalar_to_template_wf(inputs_dict, name='template_map', qsirecon_suffix='DKI')


def test_template_map_splits_the_cohort(monkeypatch, tmp_path):
    """MNIInfant+1 is written as space-MNIInfant with a cohort-1 entity."""
    wf = _build(monkeypatch, tmp_path, 'MNIInfant+1', 'MNIInfant:cohort-1')

    mapper = wf.get_node('template_mapper')
    assert mapper.inputs.template_space == 'MNIInfant'
    assert mapper.inputs.template_cohort == '1'

    ds_scalar = wf.get_node('scalar_output_wf').get_node('ds_scalar')
    assert ds_scalar.inputs.cohort == '1'
    assert 'MNIInfant (cohort 1) template space' in wf.__desc__


def test_template_map_without_a_cohort(monkeypatch, tmp_path):
    wf = _build(monkeypatch, tmp_path, 'MNI152NLin2009cAsym', 'MNI152NLin2009cAsym')

    mapper = wf.get_node('template_mapper')
    assert mapper.inputs.template_space == 'MNI152NLin2009cAsym'
    assert not isdefined(mapper.inputs.template_cohort)
    assert not isdefined(wf.get_node('scalar_output_wf').get_node('ds_scalar').inputs.cohort)


def test_cohort_scalar_filename(tmp_path):
    """The space and cohort entities give a valid BIDS name for an infant template."""
    in_file = tmp_path / 'fa.nii.gz'
    nb.Nifti1Image(np.zeros((2, 2, 2), dtype='float32'), np.eye(4)).to_filename(in_file)
    source_file = tmp_path / 'in' / 'sub-01' / 'ses-1' / 'dwi' / DWI_NAME
    source_file.parent.mkdir(parents=True)
    source_file.touch()

    result = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        dismiss_entities=['desc'],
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
