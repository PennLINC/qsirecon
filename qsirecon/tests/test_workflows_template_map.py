"""Tests for the errors of the template_map action."""

import pytest

from qsirecon import config
from qsirecon.workflows.recon.scalar_mapping import init_scalar_to_template_wf

DWI_FILE = 'sub-01_space-ACPC_res-nativemin_desc-preproc_dwi.nii.gz'


@pytest.mark.parametrize('infant', [False, True])
def test_template_map_without_transforms(monkeypatch, infant):
    """With anatomical data but no transforms, the error points to QSIPrep's --output-spaces.

    QSIPrep 26.2 and later writes template transforms only for the templates listed in
    its --output-spaces, which lists none by default.
    """
    monkeypatch.setattr(config.workflow, 'infant', infant)
    template = 'MNIInfant' if infant else 'MNI152NLin2009cAsym'
    inputs_dict = {
        'dwi_file': DWI_FILE,
        'has_qsiprep_anat': True,
        'has_qsiprep_anat_transforms': False,
        'template_output_space': None,
    }

    with pytest.raises(ValueError, match='action: template_map') as exc:
        init_scalar_to_template_wf(inputs_dict, name='template_map')

    message = str(exc.value)
    assert f'between AC-PC and {template} space' in message
    assert DWI_FILE in message
    assert f'Rerun QSIPrep with {template} in --output-spaces' in message
    assert 'anat-modality none' not in message


def test_template_map_without_anatomical_data(monkeypatch):
    """Without anatomical data, the error says that nothing can be mapped to a template."""
    monkeypatch.setattr(config.workflow, 'infant', False)
    inputs_dict = {
        'dwi_file': DWI_FILE,
        'has_qsiprep_anat': False,
        'has_qsiprep_anat_transforms': False,
        'template_output_space': None,
    }

    with pytest.raises(ValueError, match='--anat-modality none') as exc:
        init_scalar_to_template_wf(inputs_dict, name='template_map')

    assert '--output-spaces' not in str(exc.value)
