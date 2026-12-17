"""Bundle shape workflow tests with synthetic tractograms."""

import csv
import json
from pathlib import Path
from shutil import which
from subprocess import CompletedProcess

import nibabel as nb
import numpy as np
import pytest
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import save_tractogram

from qsirecon import config
from qsirecon.interfaces.bundle_shape import BundleShape
from qsirecon.workflows.base import _load_recon_spec
from qsirecon.workflows.recon.build_workflow import init_dwi_recon_workflow
from qsirecon.workflows.recon.bundle_shape import init_bundle_shape_wf


@pytest.mark.parametrize(
    ('preset', 'source', 'suffix', 'fields'),
    [
        (
            'dsi_studio_autotrack',
            'autotrackgqi',
            'DSIStudio',
            ['tck_files', 'bundle_names'],
        ),
        ('ss3t_fod_autotrack', 'autotrack_fod', 'SS3TAutoTrack', ['tck_files', 'bundle_names']),
        ('mrtrix_multishell_msmt_tractseg', 'tractseg', 'TractSeg', ['tck_files', 'bundle_names']),
        ('pyafq_tractometry', 'pyafq_tractometry', 'PYAFQ', ['bundle_tractogram']),
        (
            'mrtrix_multishell_msmt_pyafq_tractometry',
            'pyafq_tractometry',
            'PYAFQ',
            ['bundle_tractogram'],
        ),
    ],
)
def test_bundle_shape_spec(tmp_path, monkeypatch, preset, source, suffix, fields):
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path)
    monkeypatch.setattr(config.nipype, 'omp_nthreads', 1)
    monkeypatch.setattr(
        'qsirecon.workflows.recon.dsi_studio._get_dsi_studio_bundles',
        lambda *args, **kwargs: ['Association_ArcuateFasciculusL'],
    )
    spec = _load_recon_spec(preset)

    inputs = {'has_qsiprep_anat': True, 'shell_scheme': 'multishell'}
    workflow = init_dwi_recon_workflow(spec, inputs)
    upstream = workflow.get_node(source)
    downstream = workflow.get_node('bundle_shape')
    assert set(workflow._graph[upstream][downstream]['connect']) == {
        (f'outputnode.{field}', f'inputnode.{field}') for field in fields
    }
    sink = downstream.get_node('ds_bundle_shape')
    assert Path(sink.inputs.base_directory) == tmp_path / 'derivatives' / f'qsirecon-{suffix}'
    if source == 'pyafq_tractometry':
        assert upstream.get_node('run_afq').inputs.export_bundle_tractogram
    elif source == 'tractseg':
        next(node for node in spec['nodes'] if node['name'] == source)['parameters'][
            'do_tracking'
        ] = False
        with pytest.raises(ValueError, match='needs per-bundle streamlines'):
            init_dwi_recon_workflow(spec, inputs)


@pytest.mark.skipif(which('trx-shape') is None, reason='requires the trx-shape executable')
@pytest.mark.parametrize(
    ('extension', 'n_bundles'),
    [('tck', 1), ('tck', 2), ('trk', 2), ('trx', 2)],
)
def test_bundle_shape_derivative(tmp_path, monkeypatch, extension, n_bundles):
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path)
    workflow = init_bundle_shape_wf(qsirecon_suffix='test')
    workflow.base_dir = str(tmp_path / 'work')
    source = (
        tmp_path / 'sub-01' / 'ses-02' / 'dwi' / 'sub-01_ses-02_space-ACPC_desc-preproc_dwi.nii.gz'
    )
    source.parent.mkdir(parents=True)
    source.touch()
    workflow.get_node('ds_bundle_shape').inputs.source_file = str(source)
    inputs = workflow.get_node('inputnode').inputs

    x = np.linspace(0, 20, 11)
    streamlines = [np.column_stack((x, np.full_like(x, y), np.ones_like(x))) for y in (3, 4, 5)]
    names = ['AF_left', 'Right AF'][:n_bundles]
    if extension == 'tck':
        paths = [str(tmp_path / f'bundle_{i}.tck') for i in range(n_bundles)]
        for path, points in zip(paths, (streamlines, [])[:n_bundles], strict=True):
            nb.streamlines.save(nb.streamlines.Tractogram(points, affine_to_rasmm=np.eye(4)), path)
        # Nipype's OutputMultiObject returns a scalar when tracking finds one bundle.
        inputs.tck_files = paths[0] if n_bundles == 1 else paths
        inputs.bundle_names = names[0] if n_bundles == 1 else names
    else:
        _save_pyafq_bundles(tmp_path, names, streamlines, extension)
        inputs.bundle_tractogram = str(tmp_path / f'bundles.{extension}')

    workflow.run()
    dwi_dir = tmp_path / 'derivatives' / 'qsirecon-test' / 'sub-01' / 'ses-02' / 'dwi'
    tsv = dwi_dir / 'sub-01_ses-02_space-ACPC_desc-bundleshape_bundlestats.tsv'
    with tsv.open() as fobj:
        rows = list(csv.DictReader(fobj, delimiter='\t'))
    assert [row['bundle'] for row in rows] == names
    assert [row['bundle_label'] for row in rows] == ['AFleft', 'RightAF'][:n_bundles]
    first = rows[0]
    assert int(first['n_streamlines']) == 3
    assert float(first['mean_length_mm']) == pytest.approx(20)
    assert float(first['curl']) == pytest.approx(1)
    assert float(first['quarter_1_volume_mm3']) > 0
    assert float(first['end_radius_mm']) > 0
    if n_bundles == 2:
        assert rows[1]['n_streamlines'] == ('0' if extension == 'tck' else '1')
        if extension == 'tck':
            assert rows[1]['mean_length_mm'] == 'n/a'
    metadata = json.loads(tsv.with_suffix('.json').read_text())
    assert metadata['bundle_label']['Description']
    assert metadata['n_streamlines']['Description']
    assert metadata['mean_length_mm']['Units'] == 'mm'
    assert metadata['volume_mm3']['Units'] == 'mm^3'
    assert metadata['SoftwareVersion']
    assert 'https://doi.org/10.1016/j.neuroimage.2020.117329' in metadata['ReferencesAndLinks']
    assert 'https://doi.org/10.52294/001c.154022' in metadata['ReferencesAndLinks']


@pytest.mark.parametrize(
    ('returncode', 'stdout', 'stderr', 'error'),
    [
        (1, '', 'cannot measure this bundle', 'cannot measure this bundle'),
        (0, 'invalid JSON', '', 'Expecting value'),
        (0, '{"end_regions": []}', '', 'quarter_volumes_mm3'),
        (0, '{"quarter_volumes_mm3": [], "end_regions": null}', '', 'Expected lists'),
        (0, '{"quarter_volumes_mm3": [], "end_regions": [{}]}', '', "'end'"),
    ],
    ids=['nonzero-exit', 'invalid-json', 'missing-key', 'null-list', 'invalid-region'],
)
@pytest.mark.parametrize('all_fail', [False, True], ids=['partial-failure', 'total-failure'])
def test_shape_measurement_failure(
    tmp_path, monkeypatch, caplog, returncode, stdout, stderr, error, all_fail
):
    failed_file = tmp_path / 'failed.tck'
    good_file = tmp_path / 'good.tck'
    points = np.array([[0, 0, 0], [10, 0, 0]], dtype=np.float32)
    for path, streamlines in ((failed_file, [points, points]), (good_file, [points])):
        tractogram = nb.streamlines.Tractogram(streamlines, affine_to_rasmm=np.eye(4))
        nb.streamlines.save(tractogram, str(path))

    def fake_run(command, **kwargs):
        if command[1] == '--version':
            return CompletedProcess(command, 0, stdout='trx-shape 0.1.0\n')
        if all_fail or command[2] == str(failed_file):
            return CompletedProcess(command, returncode, stdout=stdout, stderr=stderr)
        measures = {'mean_length_mm': 10, 'quarter_volumes_mm3': [], 'end_regions': []}
        return CompletedProcess(command, 0, stdout=json.dumps(measures))

    monkeypatch.setattr('qsirecon.interfaces.bundle_shape.subprocess.run', fake_run)
    interface = BundleShape(
        bundle_names=['Failed_bundle', 'Good_bundle'],
        tck_files=[str(failed_file), str(good_file)],
    )
    if all_fail:
        with pytest.raises(RuntimeError, match='failed for all 2 nonempty bundles') as exc_info:
            interface.run(cwd=tmp_path)
        assert error in str(exc_info.value)
        assert not (tmp_path / 'bundle_shape.tsv').exists()
        return

    result = interface.run(cwd=tmp_path)
    with Path(result.outputs.out_file).open() as fobj:
        rows = list(csv.DictReader(fobj, delimiter='\t'))

    assert [(row['bundle'], row['n_streamlines'], row['mean_length_mm']) for row in rows] == [
        ('Failed_bundle', '2', 'n/a'),
        ('Good_bundle', '1', '10'),
    ]
    assert "bundle 'Failed_bundle'" in caplog.text
    assert error in caplog.text


def _save_pyafq_bundles(tmp_path, names, streamlines, extension):
    from AFQ.utils.streamlines import SegmentedSFT
    from trx import io as trx_io
    from trx.trx_file_memmap import TrxFile

    reference = nb.Nifti1Image(np.zeros((30, 10, 10), dtype=np.uint8), np.eye(4))
    segmented = SegmentedSFT(
        {
            names[0]: StatefulTractogram(streamlines, reference, Space.RASMM),
            names[1]: StatefulTractogram(streamlines[:1], reference, Space.RASMM),
        }
    )
    path = str(tmp_path / f'bundles.{extension}')
    if extension == 'trk':
        save_tractogram(segmented.sft, path)
    else:
        trx = TrxFile.from_sft(segmented.sft)
        trx.groups = segmented.bundle_idxs
        trx_io.save(trx, path)
    (tmp_path / 'bundles.json').write_text(json.dumps(segmented.sidecar_info))
