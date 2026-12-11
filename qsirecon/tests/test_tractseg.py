"""Tests for the TractSeg recon action."""

import json

import nibabel as nb
import numpy as np
import pytest

from qsirecon import config
from qsirecon.interfaces.tractseg import (
    TractSeg,
    _predict_mean_of_3_directions,
    check_peaks_image,
    get_tractseg_bundle_names,
)
from qsirecon.workflows.recon.build_workflow import _check_tractseg_inputs
from qsirecon.workflows.recon.tractseg import _check_params, init_tractseg_wf

# QSIPrep writes LPS+ images
LPS_AFFINE = np.array(
    [
        [-2.0, 0.0, 0.0, 90.0],
        [0.0, -2.0, 0.0, 126.0],
        [0.0, 0.0, 2.0, -72.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def _rotated_affine(degrees):
    """LPS_AFFINE rotated about the z axis."""
    angle = np.radians(degrees)
    rotation = np.eye(4)
    rotation[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    return rotation @ LPS_AFFINE


@pytest.fixture
def tractseg_config(tmp_path, monkeypatch):
    monkeypatch.setattr(config.nipype, 'omp_nthreads', 2)
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path)


def test_check_params_defaults():
    """Both segmentations of the TractQuerier+ bundles are the default."""
    assert _check_params({}) == (
        ['tract_segmentation', 'endings_segmentation'],
        'TractQuerier+',
        False,
    )
    assert _check_params({'output_types': 'tract_segmentation', 'tract_definition': 'xtract'}) == (
        ['tract_segmentation'],
        'xtract',
        False,
    )


@pytest.mark.parametrize(
    ('params', 'message'),
    [
        ({'output_types': ['TOM']}, 'output_types'),
        ({'output_types': []}, 'output_types'),
        ({'tract_definition': 'xtract'}, 'TractQuerier\\+ bundle definitions'),
        ({'tract_definition': 'AFQ'}, 'tract_definition'),
        ({'get_probabilities': 'yes'}, 'get_probabilities'),
        ({'threshold': 0.3}, 'Unknown TractSeg parameters: threshold'),
    ],
)
def test_check_params_rejects(params, message):
    """Invalid parameters fail when the workflow is built, not when TractSeg runs."""
    with pytest.raises(ValueError, match=message):
        _check_params(params)


@pytest.mark.parametrize('get_probabilities', [False, True])
def test_init_tractseg_wf(tractseg_config, get_probabilities):
    """One TractSeg node and one datasink per output type, with BIDS entities for each."""
    workflow = init_tractseg_wf(
        {},
        name='tractseg',
        qsirecon_suffix='TractSeg',
        params={'get_probabilities': get_probabilities},
    )
    nodes = set(workflow.list_node_names())
    assert {
        'extract_peaks',
        'run_tract_segmentation',
        'run_endings_segmentation',
        'ds_tractseg_peaks',
        'ds_tractseg_tract_segmentation',
        'ds_tractseg_endings_segmentation',
    } <= nodes

    ds_endings = workflow.get_node('ds_tractseg_endings_segmentation')
    assert ds_endings.inputs.model == 'tractseg'
    assert ds_endings.inputs.bundles == 'tractquerier'
    assert ds_endings.inputs.param == 'endings'
    assert ds_endings.inputs.suffix == ('probseg' if get_probabilities else 'mask')
    assert workflow.get_node('extract_peaks').inputs.num == 3
    assert workflow.get_node('run_tract_segmentation').inputs.nr_cpus == 2


def test_init_tractseg_wf_xtract(tractseg_config):
    """The XTRACT definitions only segment bundles."""
    workflow = init_tractseg_wf(
        {},
        name='tractseg',
        qsirecon_suffix='TractSeg',
        params={'output_types': ['tract_segmentation'], 'tract_definition': 'xtract'},
    )
    nodes = set(workflow.list_node_names())
    assert 'run_endings_segmentation' not in nodes
    assert workflow.get_node('ds_tractseg_tract_segmentation').inputs.bundles == 'xtract'


def _tractseg_spec(input_name, upstream):
    tractseg_node = {
        'name': 'tractseg',
        'software': 'TractSeg',
        'action': 'tract_segmentation',
        'input': input_name,
    }
    return {'nodes': [upstream, tractseg_node]}


CSD_NODE = {
    'name': 'msmt_csd',
    'software': 'MRTrix3',
    'action': 'csd',
    'parameters': {'fod': {'algorithm': 'msmt_csd'}, 'response': {'algorithm': 'dhollander'}},
}


@pytest.mark.parametrize(
    ('input_name', 'upstream'),
    [
        # The QSIPrep outputs directly
        ('qsirecon', CSD_NODE),
        # A csd node that only estimates response functions
        ('msmt_csd', {**CSD_NODE, 'parameters': {'response': {'algorithm': 'dhollander'}}}),
        # Another kind of node
        ('dki', {'name': 'dki', 'software': 'Dipy', 'action': 'DKI_reconstruction'}),
    ],
)
def test_tractseg_needs_fod_input(input_name, upstream):
    """TractSeg nodes without an upstream FOD estimate fail when the workflow is built."""
    with pytest.raises(ValueError, match='MRtrix3 "csd" node with "fod" parameters'):
        _check_tractseg_inputs(_tractseg_spec(input_name, upstream))


def test_tractseg_fod_input_accepted():
    _check_tractseg_inputs(_tractseg_spec('msmt_csd', CSD_NODE))


@pytest.mark.parametrize(
    ('shape', 'affine', 'message'),
    [
        ((5, 5, 5, 6), LPS_AFFINE, '9 volumes'),
        ((5, 5, 5), LPS_AFFINE, '9 volumes'),
        # Voxel axes in another order
        ((5, 5, 5, 9), LPS_AFFINE[[1, 0, 2, 3]], 'oriented'),
        # LPS, but rotated 30 degrees about the z axis
        ((5, 5, 5, 9), _rotated_affine(30), 'oblique'),
    ],
)
def test_check_peaks_image_rejects(shape, affine, message):
    with pytest.raises(ValueError, match=message):
        check_peaks_image(nb.Nifti1Image(np.zeros(shape, dtype=np.float32), affine))


@pytest.mark.parametrize(
    'affine',
    [LPS_AFFINE, np.diag([2.0, 2.0, 2.0, 1.0]), _rotated_affine(10)],
)
def test_check_peaks_image_accepts(affine):
    check_peaks_image(nb.Nifti1Image(np.zeros((5, 5, 5, 9), dtype=np.float32), affine))


def test_bundle_names():
    """The bundle names come from TractSeg's own configurations."""
    bundles = get_tractseg_bundle_names('tract_segmentation', 'TractQuerier+')
    assert len(bundles) == 72
    assert bundles[:2] == ['AF_left', 'AF_right']

    endings = get_tractseg_bundle_names('endings_segmentation', 'TractQuerier+')
    assert len(endings) == 2 * len(bundles)
    assert {name.rsplit('_', 1)[1] for name in endings} == {'b', 'e'}

    assert get_tractseg_bundle_names('tract_segmentation', 'xtract') != bundles


@pytest.mark.parametrize('get_probabilities', [False, True])
def test_tractseg_interface(tmp_path, monkeypatch, get_probabilities):
    """The interface hands TractSeg data in MNI voxel order and puts the result back."""
    rng = np.random.default_rng(0)
    peaks = rng.random((6, 7, 8, 9), dtype=np.float32)
    peaks_file = tmp_path / 'peaks.nii.gz'
    nb.Nifti1Image(peaks, LPS_AFFINE).to_filename(peaks_file)
    n_bundles = len(get_tractseg_bundle_names('tract_segmentation', 'TractQuerier+'))

    from tractseg.libs import direction_merger

    original_predict = direction_merger.get_seg_single_img_3_directions
    calls = {}

    def fake_run_tractseg(data, output_type, **kwargs):
        calls['data'] = data.copy()
        calls['kwargs'] = kwargs
        calls['predict'] = direction_merger.get_seg_single_img_3_directions
        # Copy the first peak's x component into every bundle, so the orientation can be checked
        return np.repeat(data[..., :1], n_bundles, axis=3) > 0.5

    monkeypatch.setattr('tractseg.python_api.run_tractseg', fake_run_tractseg)
    monkeypatch.chdir(tmp_path)

    result = TractSeg(
        peaks_file=str(peaks_file),
        output_type='tract_segmentation',
        get_probabilities=get_probabilities,
        nr_cpus=3,
    ).run()

    # LPS has the y axis reversed relative to MNI space (LAS)
    np.testing.assert_array_equal(calls['data'], peaks[:, ::-1])
    assert calls['kwargs']['get_probs'] is get_probabilities
    assert calls['kwargs']['nr_cpus'] == 3
    assert calls['kwargs']['tract_definition'] == 'TractQuerier+'
    # TractSeg uses the low-memory merge while it runs, and its own function afterwards
    assert calls['predict'] is _predict_mean_of_3_directions
    assert direction_merger.get_seg_single_img_3_directions is original_predict

    out_img = nb.load(result.outputs.out_file)
    assert out_img.shape == (6, 7, 8, n_bundles)
    np.testing.assert_array_equal(out_img.affine, LPS_AFFINE)
    assert out_img.get_data_dtype() == (np.float32 if get_probabilities else np.uint8)
    np.testing.assert_array_equal(np.asanyarray(out_img.dataobj)[..., 0], peaks[..., 0] > 0.5)

    metadata = result.outputs.metadata
    assert metadata['BundleNames'] == result.outputs.bundle_names
    assert len(metadata['BundleNames']) == n_bundles
    assert metadata['Probabilities'] is get_probabilities
    json.dumps(metadata)


@pytest.mark.parametrize('probs', [False, True])
def test_predict_mean_of_3_directions(monkeypatch, probs):
    """The running-sum merge gives exactly what TractSeg's own merge gives."""
    from types import SimpleNamespace

    from tractseg.libs import direction_merger, trainer

    rng = np.random.default_rng(0)
    predictions = {direction: rng.random((9, 10, 11, 12), dtype=np.float32) for direction in 'xyz'}

    def fake_predict_img(Config, model, data_loader, **kwargs):
        # Each call returns a new array, as TractSeg's does
        return predictions[Config.SLICE_DIRECTION].copy(), None

    monkeypatch.setattr(trainer, 'predict_img', fake_predict_img)
    monkeypatch.setattr(
        'tractseg.data.data_loader_inference.DataLoaderInference',
        lambda Config, **kwargs: None,
    )
    monkeypatch.setattr(direction_merger, 'DataLoaderInference', lambda Config, **kwargs: None)
    kwargs = {'data': None, 'scale_to_world_shape': False, 'only_prediction': True}

    expected, _ = direction_merger.get_seg_single_img_3_directions(
        SimpleNamespace(),
        None,
        **kwargs,
    )
    merged, _ = _predict_mean_of_3_directions(SimpleNamespace(), None, **kwargs)

    np.testing.assert_array_equal(
        direction_merger.mean_fusion(0.5, merged, probs=probs),
        direction_merger.mean_fusion(0.5, expected, probs=probs),
    )
