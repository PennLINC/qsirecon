"""Tests for the TractSeg recon action."""

import json
import os.path as op

import nibabel as nb
import numpy as np
import pytest

from qsirecon import config
from qsirecon.interfaces.tractseg import (
    TractSeg,
    TractSegTracking,
    _predict_mean_of_3_directions,
    check_peaks_image,
    get_tractseg_bundle_names,
)
from qsirecon.workflows.recon.build_workflow import (
    _check_bundle_map_input,
    _check_tractseg_inputs,
)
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
TRACKING_ENABLED = {
    'output_types': ['tract_segmentation', 'endings_segmentation', 'TOM'],
    'do_tracking': True,
}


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
    monkeypatch.setattr(config.execution, 'sloppy', False)


def test_check_params_defaults():
    """By default, only the two segmentations run on TractQuerier+ bundles."""
    assert _check_params({}) == {
        'output_types': ['tract_segmentation', 'endings_segmentation'],
        'tract_definition': 'TractQuerier+',
        'get_probabilities': False,
        'tom_dilation': 1,
        'do_tracking': False,
        'tracking_algorithm': 'prob',
        'nr_fibers': 2000,
        'tracking_dilation': 0,
        'bundles': None,
    }
    xtract = _check_params({'output_types': 'tract_segmentation', 'tract_definition': 'xtract'})
    assert xtract['output_types'] == ['tract_segmentation']
    assert xtract['tract_definition'] == 'xtract'
    assert xtract['do_tracking'] is False


@pytest.mark.parametrize(
    ('params', 'message'),
    [
        ({'output_types': ['dm_regression']}, 'output_types'),
        ({'output_types': []}, 'output_types'),
        ({'output_types': ['TOM']}, 'requires "tract_segmentation"'),
        ({'tract_definition': 'xtract'}, 'TractQuerier\\+ bundle definitions'),
        (
            {'tract_definition': 'xtract', 'output_types': ['tract_segmentation', 'TOM']},
            'TractQuerier\\+',
        ),
        ({'tract_definition': 'AFQ'}, 'tract_definition'),
        ({'get_probabilities': 'yes'}, 'get_probabilities'),
        ({'tom_dilation': -1}, 'tom_dilation'),
        ({'do_tracking': 'yes'}, 'do_tracking'),
        ({'output_types': ['tract_segmentation'], 'do_tracking': True}, 'do_tracking'),
        ({**TRACKING_ENABLED, 'tracking_algorithm': 'iFOD2'}, 'tracking_algorithm'),
        ({**TRACKING_ENABLED, 'nr_fibers': 0}, 'nr_fibers'),
        ({**TRACKING_ENABLED, 'tracking_dilation': -1}, 'tracking_dilation'),
        ({'filter_by_endpoints': False}, 'Unknown TractSeg parameters: filter_by_endpoints'),
        ({**TRACKING_ENABLED, 'bundles': []}, 'bundles'),
        ({'threshold': 0.3}, 'Unknown TractSeg parameters: threshold'),
    ],
)
def test_check_params_rejects(params, message):
    """Invalid parameters fail when the workflow is built, not when TractSeg runs."""
    with pytest.raises(ValueError, match=message):
        _check_params(params)


@pytest.mark.parametrize('tracking_flag', [{}, {'do_tracking': False}])
@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('bundles', ['AF_left']),
        ('nr_fibers', 2000),
        ('tracking_algorithm', 'prob'),
        ('tracking_dilation', 0),
    ],
)
def test_tracking_options_require_opt_in(tracking_flag, name, value):
    """Reject tracking options unless tracking is enabled, even when TOMs are requested."""
    params = {'output_types': TRACKING_ENABLED['output_types'], **tracking_flag, name: value}
    with pytest.raises(ValueError, match=f'requires "do_tracking: true" when setting {name}'):
        _check_params(params)


@pytest.mark.parametrize('get_probabilities', [False, True])
def test_init_tractseg_wf(tractseg_config, get_probabilities):
    """TractSeg creates segmentation, TOM, tracking, and BIDS datasink nodes."""
    workflow = init_tractseg_wf(
        {},
        name='tractseg',
        qsirecon_suffix='TractSeg',
        params={**TRACKING_ENABLED, 'get_probabilities': get_probabilities},
    )
    nodes = set(workflow.list_node_names())
    assert {
        'extract_peaks',
        'run_tract_segmentation',
        'run_endings_segmentation',
        'run_TOM',
        'run_tracking',
        'clean_bundle_names',
        'ds_tractseg_peaks',
        'ds_tractseg_tract_segmentation',
        'ds_tractseg_endings_segmentation',
        'ds_tractseg_TOM',
        'ds_tckfiles',
    } <= nodes

    ds_endings = workflow.get_node('ds_tractseg_endings_segmentation')
    assert ds_endings.inputs.model == 'tractseg'
    assert ds_endings.inputs.bundles == 'tractquerier'
    assert ds_endings.inputs.param == 'endings'
    assert ds_endings.inputs.suffix == ('probseg' if get_probabilities else 'mask')

    ds_tom = workflow.get_node('ds_tractseg_TOM')
    assert ds_tom.inputs.model == 'tractseg'
    assert ds_tom.inputs.bundles == 'tractquerier'
    assert ds_tom.inputs.param == 'tom'
    assert ds_tom.inputs.suffix == 'dwimap'

    ds_tck = workflow.get_node('ds_tckfiles')
    assert ds_tck.inputs.model == 'tractseg'
    assert ds_tck.inputs.suffix == 'streamlines'
    assert ds_tck.inputs.extension == '.tck.gz'

    assert workflow.get_node('extract_peaks').inputs.num == 3
    assert workflow.get_node('run_tract_segmentation').inputs.nr_cpus == 2

    # Outputnode provides tck_files and bundle_names so bundle_map can consume TractSeg outputs
    import nipype.pipeline.engine as pe

    parent = pe.Workflow(name='parent')
    parent.add_nodes([workflow])
    _check_bundle_map_input(parent, {'name': 'bundle_means', 'input': 'tractseg'})


@pytest.mark.parametrize('include_tom', [False, True])
def test_init_tractseg_wf_no_tracking(tractseg_config, include_tom):
    """Tracking requires an explicit opt-in, including when TOMs are requested."""
    params = {}
    if include_tom:
        params['output_types'] = ['tract_segmentation', 'endings_segmentation', 'TOM']

    workflow = init_tractseg_wf(
        {},
        name='tractseg',
        qsirecon_suffix='TractSeg',
        params=params,
    )
    nodes = set(workflow.list_node_names())
    assert {'run_tract_segmentation', 'run_endings_segmentation'} <= nodes
    assert ('run_TOM' in nodes) is include_tom
    assert 'run_tracking' not in nodes
    assert 'ds_tckfiles' not in nodes
    outputnode = workflow.get_node('outputnode')
    tracking_fields = {'tck_files', 'bundle_names'}
    assert tracking_fields.isdisjoint(outputnode.inputs.traits())
    assert tracking_fields.isdisjoint(outputnode.outputs.get())


def test_init_tractseg_wf_sloppy(tractseg_config, monkeypatch):
    """Sloppy mode restricts tracking to two bundles and fewer streamlines."""
    monkeypatch.setattr(config.execution, 'sloppy', True)
    workflow = init_tractseg_wf(
        {},
        name='tractseg',
        qsirecon_suffix='TractSeg',
        params=TRACKING_ENABLED,
    )
    run_tracking = workflow.get_node('run_tracking')
    assert run_tracking.inputs.bundles == ['AF_left', 'AF_right']
    assert run_tracking.inputs.nr_fibers == 100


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
    assert 'run_TOM' not in nodes
    assert 'run_tracking' not in nodes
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

    tom_bundles = get_tractseg_bundle_names('TOM', 'TractQuerier+')
    assert tom_bundles == bundles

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


@pytest.mark.parametrize(
    ('invalid_part', 'error'),
    [
        (None, None),
        ('bundles', 'part bundle names do not match'),
        ('volumes', 'Part1 returned shape'),
    ],
)
def test_tractseg_tom_interface(tmp_path, monkeypatch, invalid_part, error):
    """TOM runs part-by-part in single-orientation mode and outputs 3 float32 vols per bundle."""
    from qsirecon.interfaces import tractseg

    rng = np.random.default_rng(1)
    peaks = rng.random((6, 7, 8, 9), dtype=np.float32)
    peaks_file = tmp_path / 'peaks.nii.gz'
    nb.Nifti1Image(peaks, LPS_AFFINE).to_filename(peaks_file)

    bundles = get_tractseg_bundle_names('TOM', 'TractQuerier+')
    n_bundles = len(bundles)
    seg_file = tmp_path / 'tract_segmentation.nii.gz'
    nb.Nifti1Image(np.ones((6, 7, 8, n_bundles), dtype=np.uint8), LPS_AFFINE).to_filename(seg_file)

    parts_called = []
    if invalid_part == 'bundles':
        get_part_names = tractseg._tom_part_bundle_names

        def fake_part_names(part):
            names = get_part_names(part)
            return [*names[:-1], names[0]] if part == 'Part1' else names

        monkeypatch.setattr(tractseg, '_tom_part_bundle_names', fake_part_names)

    def fake_run_tractseg(data, output_type, **kwargs):
        assert output_type == 'TOM'
        assert kwargs['single_orientation'] is True
        assert kwargs['peak_threshold'] == 0.3
        assert kwargs['TOM_dilation'] == 2
        assert op.exists(op.join(kwargs['tract_segmentations_path'], f'{bundles[0]}.nii.gz'))
        parts_called.append(kwargs['peak_regression_part'])
        if invalid_part == 'volumes':
            return data[..., :3]

        # 18 bundles * 3 peak components = 54 volumes per part
        return np.concatenate(
            [
                data[..., :3] + bundles.index(bundle)
                for bundle in tractseg._tom_part_bundle_names(kwargs['peak_regression_part'])
            ],
            axis=3,
        )

    monkeypatch.setattr('tractseg.python_api.run_tractseg', fake_run_tractseg)
    monkeypatch.chdir(tmp_path)

    interface = TractSeg(
        peaks_file=str(peaks_file),
        output_type='TOM',
        tract_segmentation_file=str(seg_file),
        tom_dilation=2,
        nr_cpus=2,
    )
    if error:
        with pytest.raises(RuntimeError, match=error):
            interface.run()
        return

    result = interface.run()

    assert parts_called == ['Part1', 'Part2', 'Part3', 'Part4']
    out_img = nb.load(result.outputs.out_file)
    assert out_img.shape == (6, 7, 8, 3 * n_bundles)
    assert out_img.get_data_dtype() == np.float32
    expected = np.concatenate([peaks[..., :3] + idx for idx in range(n_bundles)], axis=3)
    np.testing.assert_array_equal(np.asanyarray(out_img.dataobj), expected)
    assert 'Probabilities' not in result.outputs.metadata
    assert result.outputs.metadata['BundleNames'] == bundles
    json.dumps(result.outputs.metadata)


def test_tractseg_tracking_interface(tmp_path, monkeypatch):
    """TractSegTracking runs prob tracking with flipped affine and skips empty bundles."""
    bundles = ['AF_left', 'AF_right']
    endings = ['AF_left_b', 'AF_left_e', 'AF_right_b', 'AF_right_e']

    peaks_file = tmp_path / 'peaks.nii.gz'
    seg_file = tmp_path / 'tracts.nii.gz'
    endings_file = tmp_path / 'endings.nii.gz'
    tom_file = tmp_path / 'tom.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 9), dtype=np.float32), LPS_AFFINE).to_filename(peaks_file)
    seg_probs = np.full((4, 4, 4, 2), 0.25, dtype=np.float32)
    seg_probs[1:3, 1:3, 1:3, :] = 0.5
    nb.Nifti1Image(seg_probs, LPS_AFFINE).to_filename(seg_file)
    endings_probs = np.full((4, 4, 4, 4), 0.25, dtype=np.float32)
    endings_probs[1, 1, 1, ::2] = 0.5
    endings_probs[2, 2, 2, 1::2] = 0.75
    nb.Nifti1Image(endings_probs, LPS_AFFINE).to_filename(endings_file)
    nb.Nifti1Image(np.ones((4, 4, 4, 6), dtype=np.float32), LPS_AFFINE).to_filename(tom_file)

    calls = []

    def fake_prob_track(tom, **kwargs):
        calls.append((tom.shape, kwargs))
        if len(calls) == 1:
            return [np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)]
        return []

    monkeypatch.setattr('tractseg.libs.tractseg_prob_tracking.track', fake_prob_track)
    monkeypatch.chdir(tmp_path)

    result = TractSegTracking(
        peaks_file=str(peaks_file),
        tract_segmentation_file=str(seg_file),
        endings_segmentation_file=str(endings_file),
        tom_file=str(tom_file),
        bundle_names=bundles,
        endings_names=endings,
        algorithm='prob',
        nr_fibers=500,
    ).run()

    assert len(calls) == 2
    assert calls[0][0] == (4, 4, 4, 3)
    assert calls[0][1]['max_nr_fibers'] == 500
    assert calls[0][1]['spacing'] == pytest.approx(2.0)
    assert np.count_nonzero(calls[0][1]['bundle_mask']) == 8
    assert np.count_nonzero(calls[0][1]['start_mask']) == 1
    assert np.count_nonzero(calls[0][1]['end_mask']) == 1
    # Empty AF_right is excluded so BundleMapper won't receive an empty tractogram.
    # Nipype OutputMultiObject unwraps a single-element list to a scalar.
    assert result.outputs.bundle_names == 'AF_left'
    assert result.outputs.tck_files.endswith('AF_left.tck')


def test_tractseg_tracking_rejects_anisotropic(tmp_path):
    """TractSegTracking rejects anisotropic voxels."""
    aniso_affine = np.diag([2.0, 2.0, 3.0, 1.0])
    peaks_file = tmp_path / 'peaks.nii.gz'
    seg_file = tmp_path / 'tracts.nii.gz'
    endings_file = tmp_path / 'endings.nii.gz'
    tom_file = tmp_path / 'tom.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 9), dtype=np.float32), aniso_affine).to_filename(peaks_file)
    nb.Nifti1Image(np.ones((4, 4, 4, 1), dtype=np.uint8), aniso_affine).to_filename(seg_file)
    nb.Nifti1Image(np.ones((4, 4, 4, 2), dtype=np.uint8), aniso_affine).to_filename(endings_file)
    nb.Nifti1Image(np.ones((4, 4, 4, 3), dtype=np.float32), aniso_affine).to_filename(tom_file)

    with pytest.raises(ValueError, match='isotropic voxels'):
        TractSegTracking(
            peaks_file=str(peaks_file),
            tract_segmentation_file=str(seg_file),
            endings_segmentation_file=str(endings_file),
            tom_file=str(tom_file),
            bundle_names=['AF_left'],
            endings_names=['AF_left_b', 'AF_left_e'],
        ).run()


def test_get_mni_flip_oblique_affine():
    """get_mni_flip preserves world coordinates for rotated (oblique) affines."""
    from qsirecon.interfaces.tractseg import _flip_voxels, get_mni_flip

    angle = np.radians(10.0)
    rot = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    affine = np.eye(4)
    affine[:3, :3] = rot @ np.diag([-2.0, -2.0, 2.0])
    affine[:3, 3] = [10.0, 20.0, -5.0]
    shape = (5, 6, 7)

    flip_axes, flipped_affine = get_mni_flip(affine, shape)
    assert flip_axes == ['y']

    grid = np.arange(np.prod(shape)).reshape(shape)
    flipped_grid = _flip_voxels(grid, flip_axes)
    # Every voxel's world coordinate must match between original and flipped grids
    for ijk in [(0, 0, 0), (4, 5, 6), (2, 1, 3)]:
        val = grid[ijk]
        flipped_ijk = tuple(int(c[0]) for c in np.where(flipped_grid == val))
        np.testing.assert_allclose(
            nb.affines.apply_affine(affine, ijk),
            nb.affines.apply_affine(flipped_affine, flipped_ijk),
        )


def test_mask_and_normalize_peaks_in_place(tmp_path):
    """In-place TOM masking is bit-identical to TractSeg's mask_and_normalize_peaks."""
    from tractseg.libs import peak_utils

    from qsirecon.interfaces.tractseg import _mask_and_normalize_peaks_in_place

    rng = np.random.default_rng(42)
    bundles = ['AF_left', 'CST_right']
    for bundle in bundles:
        mask = (rng.random((6, 7, 8)) > 0.7).astype(np.uint8)
        nb.Nifti1Image(mask, LPS_AFFINE).to_filename(tmp_path / f'{bundle}.nii.gz')

    peaks = rng.normal(size=(6, 7, 8, 3 * len(bundles))).astype(np.float32)
    expected = peak_utils.mask_and_normalize_peaks(
        peaks.copy(), str(tmp_path), bundles, dilation=1, nr_cpus=1
    )
    actual = _mask_and_normalize_peaks_in_place(
        peaks.copy(), str(tmp_path), bundles, dilation=1, nr_cpus=1
    )
    np.testing.assert_array_equal(actual, expected)


def test_mask_and_normalize_peaks_without_dilation(tmp_path):
    """Zero TOM dilation uses the original mask and still normalizes the peaks."""
    from qsirecon.interfaces.tractseg import _mask_and_normalize_peaks_in_place

    mask = np.zeros((3, 3, 3), dtype=np.uint8)
    mask[1, 1, 1] = 1
    nb.Nifti1Image(mask, LPS_AFFINE).to_filename(tmp_path / 'AF_left.nii.gz')

    peaks = np.ones((3, 3, 3, 3), dtype=np.float32)
    actual = _mask_and_normalize_peaks_in_place(peaks, str(tmp_path), ['AF_left'], dilation=0)
    expected = np.zeros_like(peaks)
    expected[1, 1, 1] = 1 / np.sqrt(3)
    np.testing.assert_allclose(actual, expected)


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


def test_tractseg_tracking_det_and_bundles(tmp_path, monkeypatch):
    """Det tracking splits 4D inputs, supports bundle subsetting, and skips empty bundles."""
    import os

    bundles = ['AF_left', 'AF_right']
    endings = ['AF_left_b', 'AF_left_e', 'AF_right_b', 'AF_right_e']

    peaks_file = tmp_path / 'peaks.nii.gz'
    seg_file = tmp_path / 'tracts.nii.gz'
    endings_file = tmp_path / 'endings.nii.gz'
    tom_file = tmp_path / 'tom.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 9), dtype=np.float32), LPS_AFFINE).to_filename(peaks_file)
    nb.Nifti1Image(np.ones((4, 4, 4, 2), dtype=np.uint8), LPS_AFFINE).to_filename(seg_file)
    nb.Nifti1Image(np.ones((4, 4, 4, 4), dtype=np.uint8), LPS_AFFINE).to_filename(endings_file)
    nb.Nifti1Image(np.ones((4, 4, 4, 6), dtype=np.float32), LPS_AFFINE).to_filename(tom_file)

    def fake_track(bundle, input_file, output_dir, **kwargs):
        assert kwargs['filter_by_endpoints'] is True
        out_dir = op.join(output_dir, kwargs['tracking_folder'])
        os.makedirs(out_dir, exist_ok=True)
        streamlines = (
            [np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)]
            if bundle == 'AF_left'
            else []
        )
        tgram = nb.streamlines.Tractogram(streamlines, affine_to_rasmm=np.eye(4))
        nb.streamlines.save(tgram, op.join(out_dir, f'{bundle}.tck'))

    monkeypatch.setattr('tractseg.libs.tracking.track', fake_track)
    monkeypatch.chdir(tmp_path)

    result = TractSegTracking(
        peaks_file=str(peaks_file),
        tract_segmentation_file=str(seg_file),
        endings_segmentation_file=str(endings_file),
        tom_file=str(tom_file),
        bundle_names=bundles,
        endings_names=endings,
        algorithm='det',
        bundles=['AF_left', 'AF_right'],
        nr_fibers=100,
    ).run()
    assert result.outputs.bundle_names == 'AF_left'
    assert result.outputs.tck_files.endswith('AF_left.tck')

    with pytest.raises(ValueError, match='Unknown TractSeg bundle names'):
        TractSegTracking(
            peaks_file=str(peaks_file),
            tract_segmentation_file=str(seg_file),
            endings_segmentation_file=str(endings_file),
            tom_file=str(tom_file),
            bundle_names=bundles,
            endings_names=endings,
            bundles=['NOT_A_BUNDLE'],
        ).run()


def test_tractseg_tracking_skips_empty_mask(tmp_path, monkeypatch):
    """Prob tracking skips bundles whose mask is empty."""
    from nipype.interfaces.base import isdefined

    peaks_file = tmp_path / 'peaks.nii.gz'
    seg_file = tmp_path / 'tracts.nii.gz'
    endings_file = tmp_path / 'endings.nii.gz'
    tom_file = tmp_path / 'tom.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 9), dtype=np.float32), LPS_AFFINE).to_filename(peaks_file)
    nb.Nifti1Image(np.zeros((4, 4, 4, 1), dtype=np.uint8), LPS_AFFINE).to_filename(seg_file)
    nb.Nifti1Image(np.ones((4, 4, 4, 2), dtype=np.uint8), LPS_AFFINE).to_filename(endings_file)
    nb.Nifti1Image(np.ones((4, 4, 4, 3), dtype=np.float32), LPS_AFFINE).to_filename(tom_file)

    monkeypatch.chdir(tmp_path)
    result = TractSegTracking(
        peaks_file=str(peaks_file),
        tract_segmentation_file=str(seg_file),
        endings_segmentation_file=str(endings_file),
        tom_file=str(tom_file),
        bundle_names=['AF_left'],
        endings_names=['AF_left_b', 'AF_left_e'],
        algorithm='prob',
    ).run()
    assert not isdefined(result.outputs.tck_files)
    assert not isdefined(result.outputs.bundle_names)


def test_tractseg_interface_error_guards(tmp_path):
    """TractSeg and _split_4d_to_dir raise ValueError on invalid inputs."""
    from qsirecon.interfaces.tractseg import _split_4d_to_dir

    peaks_file = tmp_path / 'peaks.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 9), dtype=np.float32), LPS_AFFINE).to_filename(peaks_file)

    with pytest.raises(ValueError, match='TractQuerier'):
        TractSeg(
            peaks_file=str(peaks_file),
            output_type='TOM',
            tract_definition='xtract',
        ).run()

    with pytest.raises(ValueError, match='tract_segmentation_file'):
        TractSeg(peaks_file=str(peaks_file), output_type='TOM').run()

    bad_img = tmp_path / 'bad.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 2), dtype=np.uint8), LPS_AFFINE).to_filename(bad_img)
    with pytest.raises(ValueError, match='Expected 4D image'):
        _split_4d_to_dir(str(bad_img), ['AF_left'], str(tmp_path / 'out'))


def test_tractseg_workflow_helpers():
    """_check_params accepts string bundles and _format_list formats two-item lists."""
    from qsirecon.workflows.recon.tractseg import _check_params, _format_list

    parsed = _check_params({**TRACKING_ENABLED, 'bundles': 'AF_left'})
    assert parsed['bundles'] == ['AF_left']
    assert _format_list(['a', 'b']) == 'a and b'
