"""Tests for the errors of the template_map action."""

import pytest

from qsirecon import config
from qsirecon.workflows.recon.scalar_mapping import init_scalar_to_template_wf

DWI_FILE = 'sub-01_space-ACPC_res-nativemin_desc-preproc_dwi.nii.gz'


def test_template_map_without_transforms(monkeypatch):
    """With anatomical data but no transforms, the error points to QSIPrep's --output-spaces.

    QSIPrep 26.2 writes template transforms only for the templates listed in its
    --output-spaces, which lists none by default.
    """
    monkeypatch.setattr(config.workflow, 'output_spaces', None)
    inputs_dict = {
        'dwi_file': DWI_FILE,
        'has_qsiprep_anat': True,
        'has_qsiprep_anat_transforms': False,
        'output_space_xfms': [],
    }

    with pytest.raises(ValueError, match='action: template_map') as exc:
        init_scalar_to_template_wf(inputs_dict, name='template_map')

    message = str(exc.value)
    assert 'between AC-PC and MNI152NLin2009cAsym space' in message
    assert DWI_FILE in message
    assert 'Rerun QSIPrep with MNI152NLin2009cAsym in --output-spaces' in message
    assert 'anat-modality none' not in message


def test_template_map_without_infant_transforms(monkeypatch):
    """The error names the template and cohort that were requested with --output-spaces."""
    monkeypatch.setattr(config.workflow, 'output_spaces', ['MNIInfant:cohort-2'])
    inputs_dict = {
        'dwi_file': DWI_FILE,
        'has_qsiprep_anat': True,
        'has_qsiprep_anat_transforms': False,
        'output_space_xfms': [],
    }

    with pytest.raises(ValueError, match='action: template_map') as exc:
        init_scalar_to_template_wf(inputs_dict, name='template_map')

    message = str(exc.value)
    assert 'between AC-PC and MNIInfant space' in message
    assert 'Rerun QSIPrep with MNIInfant:cohort-2 in --output-spaces' in message
    assert '--bids-filter-file' not in message


def test_template_map_without_requested_transforms(monkeypatch):
    """The error names every requested template once, whatever its resolutions."""
    monkeypatch.setattr(
        config.workflow,
        'output_spaces',
        ['MNIInfant:cohort-auto:res-1:res-2mm', 'MNI152NLin6Asym'],
    )
    inputs_dict = {
        'dwi_file': DWI_FILE,
        'has_qsiprep_anat': True,
        'has_qsiprep_anat_transforms': False,
        'output_space_xfms': [],
    }

    with pytest.raises(ValueError, match='action: template_map') as exc:
        init_scalar_to_template_wf(inputs_dict, name='template_map')

    message = str(exc.value)
    assert 'between AC-PC and MNIInfant, MNI152NLin6Asym space' in message
    assert 'Rerun QSIPrep with MNIInfant MNI152NLin6Asym in --output-spaces' in message


def test_template_map_without_anatomical_data(monkeypatch):
    """Without anatomical data, the error says that nothing can be mapped to a template."""
    monkeypatch.setattr(config.workflow, 'output_spaces', None)
    inputs_dict = {
        'dwi_file': DWI_FILE,
        'has_qsiprep_anat': False,
        'has_qsiprep_anat_transforms': False,
        'output_space_xfms': [],
    }

    with pytest.raises(ValueError, match='--anat-modality none') as exc:
        init_scalar_to_template_wf(inputs_dict, name='template_map')

    assert '--output-spaces' not in str(exc.value)
