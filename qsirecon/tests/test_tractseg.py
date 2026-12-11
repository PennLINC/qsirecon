"""Tests for the TractSeg recon action."""

import importlib.util
import json
import multiprocessing
import os.path as op
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

from qsirecon import config
from qsirecon.interfaces.tractseg import (
    TOM_PARTS,
    TractSeg,
    TractSegTracking,
    _mask_and_normalize_peaks_in_place,
    _patch_tractseg,
    _predict_mean_of_3_directions,
    _tom_part_bundle_names,
    check_peaks_image,
    get_mni_flip,
    get_tractseg_bundle_names,
)
from qsirecon.utils.misc import remove_non_alphanumeric
from qsirecon.workflows.recon.build_workflow import _check_tractseg_inputs
from qsirecon.workflows.recon.tractseg import _check_params, init_tractseg_wf

ALL_OUTPUT_TYPES = ['tract_segmentation', 'endings_segmentation', 'TOM', 'tracking']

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
        2000,
    )
    assert _check_params({'output_types': 'tract_segmentation', 'tract_definition': 'xtract'}) == (
        ['tract_segmentation'],
        'xtract',
        False,
        2000,
    )


def test_check_params_tracking():
    """TOMs and tracking are opt-in, with everything they need."""
    assert _check_params({'output_types': ALL_OUTPUT_TYPES, 'nr_fibers': 100}) == (
        ALL_OUTPUT_TYPES,
        'TractQuerier+',
        False,
        100,
    )
    assert _check_params({'output_types': ['tract_segmentation', 'TOM']})[0] == [
        'tract_segmentation',
        'TOM',
    ]


@pytest.mark.parametrize(
    ('params', 'message'),
    [
        ({'output_types': ['density_map']}, 'output_types'),
        ({'output_types': []}, 'output_types'),
        ({'output_types': ['TOM']}, '"TOM" needs tract_segmentation'),
        (
            {'output_types': ['tract_segmentation', 'TOM', 'tracking']},
            '"tracking" needs endings_segmentation',
        ),
        (
            {'output_types': ['tract_segmentation', 'endings_segmentation', 'tracking']},
            '"tracking" needs TOM',
        ),
        ({'tract_definition': 'xtract'}, 'Remove endings_segmentation'),
        (
            {'output_types': ['tract_segmentation', 'TOM'], 'tract_definition': 'xtract'},
            'Remove TOM',
        ),
        ({'tract_definition': 'AFQ'}, 'tract_definition'),
        ({'get_probabilities': 'yes'}, 'get_probabilities'),
        (
            {'output_types': ['tract_segmentation', 'TOM'], 'get_probabilities': True},
            'binary bundle masks',
        ),
        ({'nr_fibers': 100}, 'only used if'),
        ({'output_types': ALL_OUTPUT_TYPES, 'nr_fibers': 0}, 'positive integer'),
        ({'output_types': ALL_OUTPUT_TYPES, 'nr_fibers': True}, 'positive integer'),
        ({'output_types': ALL_OUTPUT_TYPES, 'nr_fibers': '100'}, 'positive integer'),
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


def test_init_tractseg_wf_tracking(tractseg_config):
    """TOMs are masked by the bundle masks, and tracking uses all three outputs."""
    workflow = init_tractseg_wf(
        {},
        name='tractseg',
        qsirecon_suffix='TractSeg',
        params={'output_types': ALL_OUTPUT_TYPES, 'nr_fibers': 500},
    )
    nodes = set(workflow.list_node_names())
    assert {
        'run_TOM',
        'run_tracking',
        'ds_tractseg_TOM',
        'ds_tractseg_tracking',
        'clean_tractseg_bundle_names',
    } <= nodes

    def sources(node_name):
        node = workflow.get_node(node_name)
        return {
            (src.name, dest_field)
            for src, _, data in workflow._graph.in_edges(node, data=True)
            for _, dest_field in data['connect']
        }

    assert ('run_tract_segmentation', 'tract_segmentation_file') in sources('run_TOM')
    assert sources('run_tracking') >= {
        ('run_TOM', 'tom_file'),
        ('run_tract_segmentation', 'tract_segmentation_file'),
        ('run_endings_segmentation', 'endings_segmentation_file'),
    }

    ds_tom = workflow.get_node('ds_tractseg_TOM')
    assert (ds_tom.inputs.bundles, ds_tom.inputs.param, ds_tom.inputs.suffix) == (
        'tractquerier',
        'tom',
        'dwimap',
    )
    ds_tracking = workflow.get_node('ds_tractseg_tracking')
    assert ds_tracking.inputs.suffix == 'streamlines'
    assert ds_tracking.inputs.extension == '.tck.gz'
    # bundle_map nodes can use the tractograms, as they use DSI Studio AutoTrack's
    assert {'tck_files', 'bundle_names'} <= set(workflow.get_node('outputnode').outputs.get())
    run_tracking = workflow.get_node('run_tracking')
    assert run_tracking.inputs.nr_fibers == 500
    assert run_tracking.inputs.nr_cpus == 2
    assert 'TOM' in workflow.__desc__
    assert '500 streamlines' in workflow.__desc__


def test_init_tractseg_wf_default_has_no_tracking(tractseg_config):
    """The default spends no time or memory on TOMs."""
    workflow = init_tractseg_wf({}, name='tractseg', qsirecon_suffix='TractSeg', params={})
    nodes = set(workflow.list_node_names())
    assert not {'run_TOM', 'run_tracking'} & nodes
    assert 'TOM' not in workflow.__desc__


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


def _weights_path(output_type, monkeypatch, **kwargs):
    """Run TractSeg's own run_tractseg up to loading a network, and return its weights path."""
    from tractseg.libs import utils
    from tractseg.python_api import run_tractseg

    class LoadedWeights(Exception):
        pass

    def fake_model(Config, inference):
        raise LoadedWeights(Config.WEIGHTS_PATH)

    monkeypatch.setattr(utils, 'download_pretrained_weights', lambda **kwargs: None)
    monkeypatch.setattr('tractseg.python_api.BaseModel', fake_model)
    data = np.random.default_rng(0).random((6, 6, 6, 9)).astype(np.float32)
    with pytest.raises(LoadedWeights) as caught:
        run_tractseg(data, output_type, nr_cpus=1, **kwargs)

    return caught.value.args[0]


def test_tom_weights_dir(tmp_path, monkeypatch):
    """With the patch, TractSeg loads the TOM weights from TRACTSEG_WEIGHTS_DIR, not HOME."""
    from tractseg.libs.system_config import SystemConfig

    weights_dir = str(tmp_path / 'weights')
    monkeypatch.setattr(SystemConfig, 'WEIGHTS_DIR', weights_dir)
    home = SystemConfig.TRACT_SEG_HOME
    assert home != weights_dir

    # TractSeg 2.10 on its own ignores WEIGHTS_DIR for TOMs
    unpatched = _weights_path('TOM', monkeypatch, peak_regression_part='Part1')
    assert op.dirname(unpatched) == home

    with _patch_tractseg():
        patched = _weights_path('TOM', monkeypatch, peak_regression_part='Part1')

    assert op.dirname(patched) == weights_dir
    assert SystemConfig.TRACT_SEG_HOME == home


def test_fetched_weights_cover_tractseg():
    """The weights script fetches every network the TractSeg action can load."""
    script = Path(__file__).parents[2] / 'scripts' / 'fetch_tractseg_weights.py'
    if not script.exists():
        pytest.skip('The scripts directory is not available.')

    spec = importlib.util.spec_from_file_location('fetch_tractseg_weights', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    monkeypatch = pytest.MonkeyPatch()
    try:
        loaded = {
            op.basename(_weights_path('tract_segmentation', monkeypatch)),
            op.basename(_weights_path('endings_segmentation', monkeypatch)),
            op.basename(
                _weights_path('tract_segmentation', monkeypatch, tract_definition='xtract')
            ),
        }
        with _patch_tractseg():
            loaded |= {
                op.basename(_weights_path('TOM', monkeypatch, peak_regression_part=part))
                for part in TOM_PARTS
            }
    finally:
        monkeypatch.undo()

    assert loaded == set(module.WEIGHTS)


@pytest.mark.parametrize(
    'affine',
    [LPS_AFFINE, np.diag([2.0, 2.0, 2.0, 1.0]), _rotated_affine(15)],
)
def test_get_mni_flip(affine):
    """The flipped affine maps flipped voxels to the same world coordinates."""
    shape = (6, 7, 8)
    flip_axes, flipped_affine = get_mni_flip(affine, shape)
    assert flip_axes == (['x'] if affine[0, 0] > 0 else []) + (['y'] if affine[1, 1] < 0 else [])

    ijk = np.random.default_rng(0).integers(0, 6, size=(20, 3))
    flipped_ijk = ijk.copy()
    for axis in flip_axes:
        index = 'xyz'.index(axis)
        flipped_ijk[:, index] = shape[index] - 1 - ijk[:, index]

    np.testing.assert_allclose(
        nb.affines.apply_affine(flipped_affine, flipped_ijk),
        nb.affines.apply_affine(affine, ijk),
    )
    # Once flipped, the image is in MNI orientation
    assert get_mni_flip(flipped_affine, shape)[0] == []


def test_tractseg_interface_tom(tmp_path, monkeypatch):
    """TOMs are predicted one network at a time, masked by the bundle masks, and reordered."""
    from tractseg.libs.system_config import SystemConfig

    shape = (6, 7, 8)
    rng = np.random.default_rng(0)
    peaks = rng.random((*shape, 9), dtype=np.float32)
    peaks_file = tmp_path / 'peaks.nii.gz'
    nb.Nifti1Image(peaks, LPS_AFFINE).to_filename(peaks_file)
    bundles = get_tractseg_bundle_names('tract_segmentation', 'TractQuerier+')
    masks = rng.random((*shape, len(bundles))) > 0.5
    masks_file = tmp_path / 'tracts.nii.gz'
    nb.Nifti1Image(masks.astype(np.uint8), LPS_AFFINE).to_filename(masks_file)

    monkeypatch.setattr(SystemConfig, 'WEIGHTS_DIR', str(tmp_path / 'weights'))
    calls = []

    def fake_run_tractseg(data, output_type, **kwargs):
        calls.append(kwargs)
        assert output_type == 'TOM'
        assert SystemConfig.TRACT_SEG_HOME == str(tmp_path / 'weights')
        # TractSeg reads each bundle's mask from its own file, in the orientation of the peaks
        mask_file = op.join(kwargs['tract_segmentations_path'], 'CST_left.nii.gz')
        np.testing.assert_array_equal(
            nb.load(mask_file).get_fdata(),
            masks[..., bundles.index('CST_left')],
        )
        # Each bundle's three volumes are its index in TractSeg's TOM network, and x+0, y+1, z+2
        part_bundles = _tom_part_bundle_names(kwargs['peak_regression_part'])
        values = np.repeat([100 * bundles.index(b) for b in part_bundles], 3) + np.tile(
            [0, 1, 2], len(part_bundles)
        )
        out = np.broadcast_to(values.astype(np.float32), (*data.shape[:3], values.size)).copy()
        # Mark the first voxel in MNI voxel order
        out[0, 0, 0] = -1
        return out

    monkeypatch.setattr('tractseg.python_api.run_tractseg', fake_run_tractseg)
    monkeypatch.chdir(tmp_path)
    result = TractSeg(
        peaks_file=str(peaks_file),
        output_type='TOM',
        tract_segmentation_file=str(masks_file),
        nr_cpus=3,
    ).run()

    assert [call['peak_regression_part'] for call in calls] == list(TOM_PARTS)
    assert all(call['single_orientation'] for call in calls)
    assert all(call['TOM_dilation'] == 1 for call in calls)
    assert all(call['nr_cpus'] == 3 for call in calls)

    out_img = nb.load(result.outputs.out_file)
    assert out_img.shape == (*shape, 3 * len(bundles))
    assert out_img.get_data_dtype() == np.float32
    toms = out_img.get_fdata()
    # In the order of the bundle masks
    np.testing.assert_array_equal(
        toms[-1, -1, -1],
        np.repeat(100 * np.arange(len(bundles)), 3) + np.tile([0, 1, 2], len(bundles)),
    )
    # LPS has the y axis reversed relative to MNI space, so the marked voxel comes back at y=-1
    assert (toms[0, -1, 0] == -1).all()
    assert result.outputs.bundle_names == bundles
    assert result.outputs.metadata['TractSegOutputType'] == 'TOM'
    assert 'Probabilities' not in result.outputs.metadata
    json.dumps(result.outputs.metadata)


def test_tractseg_interface_tom_needs_masks(tmp_path, monkeypatch):
    peaks_file = tmp_path / 'peaks.nii.gz'
    nb.Nifti1Image(np.ones((6, 7, 8, 9), dtype=np.float32), LPS_AFFINE).to_filename(peaks_file)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match='tract_segmentation_file'):
        TractSeg(peaks_file=str(peaks_file), output_type='TOM').run()


def _write_tracking_inputs(tmp_path, affine, shape=(16, 30, 16)):
    """A 70 mm bundle running along world y in the middle of the image, with an end at each side.

    TractSeg only keeps streamlines longer than 50 mm.
    Only the first bundle has masks; the others are empty.
    """
    bundles = get_tractseg_bundle_names('tract_segmentation', 'TractQuerier+')
    n_bundles = len(bundles)
    tom = np.zeros((*shape, 3 * n_bundles), dtype=np.float32)
    masks = np.zeros((*shape, n_bundles), dtype=np.uint8)
    endings = np.zeros((*shape, 2 * n_bundles), dtype=np.uint8)
    # Voxels whose world x and z are near the middle of the image
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing='ij'), axis=-1)
    world = nb.affines.apply_affine(affine, ijk)
    center = nb.affines.apply_affine(affine, (np.array(shape) - 1) / 2)
    in_bundle = (np.abs(world[..., 0] - center[0]) < 6) & (np.abs(world[..., 2] - center[2]) < 6)
    in_bundle &= np.abs(world[..., 1] - center[1]) < 35
    masks[..., 0] = in_bundle
    endings[..., 0] = in_bundle & (world[..., 1] < center[1] - 30)
    endings[..., 1] = in_bundle & (world[..., 1] > center[1] + 30)
    tom[in_bundle, 1] = 1  # world y

    files = {}
    for name, data in (('tom', tom), ('tracts', masks), ('endings', endings)):
        files[name] = str(tmp_path / f'{name}.nii.gz')
        nb.Nifti1Image(data, affine).to_filename(files[name])

    return files, center


@pytest.mark.parametrize('affine', [LPS_AFFINE, _rotated_affine(15)])
def test_tractseg_tracking(tmp_path, monkeypatch, affine):
    # 3 mm voxels
    affine = affine @ np.diag([1.5, 1.5, 1.5, 1.0])
    """TractSeg's own tracking follows the TOM in world coordinates, whatever the voxel order.

    QSIRecon makes forkserver the default start method, which TractSeg's tracking cannot use.
    """
    assert multiprocessing.get_start_method() == 'forkserver'
    files, center = _write_tracking_inputs(tmp_path, affine)
    monkeypatch.chdir(tmp_path)
    result = TractSegTracking(
        tom_file=files['tom'],
        tract_segmentation_file=files['tracts'],
        endings_segmentation_file=files['endings'],
        nr_fibers=20,
        nr_cpus=2,
    ).run()

    bundles = get_tractseg_bundle_names('tract_segmentation', 'TractQuerier+')
    assert result.outputs.bundle_names == bundles
    assert [op.basename(f) for f in result.outputs.out_files] == [f'{b}.tck' for b in bundles]
    streamlines = nb.streamlines.load(result.outputs.out_files[0]).streamlines
    assert len(streamlines) == 20
    points = np.concatenate(list(streamlines))
    # Along world y, within the bundle, from one end region to the other
    assert np.abs(points[:, 0] - center[0]).max() < 8
    assert np.abs(points[:, 2] - center[2]).max() < 8
    for streamline in streamlines:
        assert {np.sign(streamline[0, 1] - center[1]), np.sign(streamline[-1, 1] - center[1])} == {
            -1,
            1,
        }

    # Bundles with empty masks get empty tractograms, which are not passed on to bundle_map
    assert len(nb.streamlines.load(result.outputs.out_files[1]).streamlines) == 0
    assert result.outputs.found_files == result.outputs.out_files[:1]
    assert result.outputs.found_bundle_names == bundles[:1]
    # TractSeg's modules get the multiprocessing module back
    from tractseg.libs import fiber_utils, tractseg_prob_tracking

    assert tractseg_prob_tracking.multiprocessing is multiprocessing
    assert fiber_utils.multiprocessing is multiprocessing


def test_tractseg_tracking_needs_isotropic_voxels(tmp_path, monkeypatch):
    files, _ = _write_tracking_inputs(tmp_path, np.diag([-2.0, 2.0, 2.5, 1.0]), shape=(4, 4, 4))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match='isotropic'):
        TractSegTracking(
            tom_file=files['tom'],
            tract_segmentation_file=files['tracts'],
            endings_segmentation_file=files['endings'],
        ).run()


def test_tractseg_bids_bundle_names():
    """Each bundle keeps a distinct name once it is made alphanumeric for its BIDS entity."""
    bundles = get_tractseg_bundle_names('tract_segmentation', 'TractQuerier+')
    clean = {remove_non_alphanumeric(bundle) for bundle in bundles}
    assert len(clean) == len(bundles)
    assert 'CSTleft' in clean


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mask_and_normalize_peaks_in_place(tmp_path, dtype):
    """The in-place TOM masking gives exactly what TractSeg's own function gives."""
    from tractseg.libs import peak_utils

    rng = np.random.default_rng(0)
    shape = (9, 10, 11)
    bundles = _tom_part_bundle_names('Part1')
    for bundle in bundles:
        mask = (rng.random(shape) > 0.8).astype(np.uint8)
        nb.Nifti1Image(mask, LPS_AFFINE).to_filename(tmp_path / f'{bundle}.nii.gz')

    # Peaks in MNI voxel order, with some zero-length peaks
    peaks = rng.normal(size=(*shape, 3 * len(bundles))).astype(dtype)
    peaks[0] = 0
    expected = peak_utils.mask_and_normalize_peaks(
        peaks.copy(),
        str(tmp_path),
        bundles,
        1,
        nr_cpus=1,
    )
    result = _mask_and_normalize_peaks_in_place(peaks, str(tmp_path), bundles, 1)
    assert result is peaks
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)
