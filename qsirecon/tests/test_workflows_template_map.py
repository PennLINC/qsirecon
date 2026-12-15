"""Tests for the template_map action."""

import shutil

import nibabel as nb
import numpy as np
import pytest

from qsirecon import config
from qsirecon.interfaces import scalar_mapping
from qsirecon.interfaces.recon_scalars import DSIStudioReconScalars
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


@pytest.fixture
def warped(monkeypatch):
    """Replace ApplyTransforms with a copy, and list the images it was run on.

    ANTs is not available to the unit tests.
    """
    warped = []

    class FakeApplyTransforms:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def run(self):
            warped.append(self.kwargs['input_image'])
            shutil.copyfile(self.kwargs['input_image'], self.kwargs['output_image'])

    monkeypatch.setattr(scalar_mapping.ants, 'ApplyTransforms', FakeApplyTransforms)
    return warped


def test_template_mapper_skips_multi_volume_images(tmp_path, monkeypatch, warped):
    """Images with several volumes are skipped, and the 3D scalars are still mapped.

    MAPMRI's ``param-mapcoeffs`` is 4D, which made ApplyTransforms fail the whole node
    (PennLINC/qsirecon#421).
    """
    warnings = []
    monkeypatch.setattr(
        scalar_mapping.LOGGER,
        'warning',
        lambda msg, *args: warnings.append(msg % args),
    )

    # An image with a trailing singleton dimension is still a single scalar map.
    shapes = {'rtop': (3, 4, 5), 'mapcoeffs': (3, 4, 5, 22), 'msd': (3, 4, 5, 1)}
    paths = {}
    recon_scalars = []
    for param, shape in shapes.items():
        path = tmp_path / f'sub-01_space-ACPC_model-mapmri_param-{param}_dwimap.nii.gz'
        nb.Nifti1Image(np.ones(shape, dtype=np.float32), np.eye(4)).to_filename(path)
        paths[param] = str(path)
        recon_scalars.append({'path': str(path), 'bids': {'model': 'mapmri', 'param': param}})

    transform = tmp_path / 'xfm.h5'
    transform.touch()
    work_dir = tmp_path / 'work'
    work_dir.mkdir()

    mapper = scalar_mapping.TemplateMapper(
        recon_scalars=recon_scalars,
        template_reference_image=paths['rtop'],
        to_template_transform=str(transform),
        template_space='MNI152NLin2009cAsym',
    )
    outputs = mapper.run(cwd=str(work_dir)).outputs

    assert warped == [paths['rtop'], paths['msd']]
    assert len(outputs.template_space_scalars) == 2
    mapped_params = [info['bids']['param'] for info in outputs.template_space_scalar_info]
    assert mapped_params == ['rtop', 'msd']
    assert len(warnings) == 1
    assert paths['mapcoeffs'] in warnings[0]
    assert '(3, 4, 5, 22)' in warnings[0]


def test_template_mapper_skips_reorient_on_resample(tmp_path, warped):
    """Maps flagged with reorient_on_resample are skipped by TemplateMapper."""
    paths = {}
    recon_scalars = []
    for param, reorient in [('fa', False), ('txx', True)]:
        path = tmp_path / f'{param}.nii.gz'
        nb.Nifti1Image(np.ones((3, 4, 5), dtype=np.float32), np.eye(4)).to_filename(path)
        paths[param] = str(path)
        entry = {'path': str(path), 'bids': {'model': 'tensor', 'param': param}}
        if reorient:
            entry['reorient_on_resample'] = True
        recon_scalars.append(entry)

    transform = tmp_path / 'xfm.h5'
    transform.touch()
    work_dir = tmp_path / 'work'
    work_dir.mkdir()

    mapper = scalar_mapping.TemplateMapper(
        recon_scalars=recon_scalars,
        template_reference_image=paths['fa'],
        to_template_transform=str(transform),
        template_space='MNI152NLin2009cAsym',
    )
    mapper.run(cwd=str(work_dir))

    assert warped == [paths['fa']]


def test_dsistudio_recon_scalars_excludes_tensor_components():
    """DSI Studio tensor components (txx..tzz) are excluded from DSIStudioReconScalars."""
    for component in ('txx', 'txy', 'txz', 'tyy', 'tyz', 'tzz'):
        assert f'{component}_file' not in DSIStudioReconScalars.scalar_metadata
