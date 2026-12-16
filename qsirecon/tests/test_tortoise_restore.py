"""Tests for TORTOISE RESTORE fitting and QSIPrep noise maps."""

import json
from pathlib import Path

import nibabel as nb
import nipype.pipeline.engine as pe
import numpy as np
import pytest
from nipype.interfaces.base import isdefined

from qsirecon import config
from qsirecon.interfaces import tortoise
from qsirecon.workflows.recon.tortoise import init_tortoise_estimator_wf


@pytest.fixture
def restore_inputs(tmp_path):
    """A small DWI series with a known tensor and a QSIPrep-style sigma map."""
    source = tmp_path / 'source'
    source.mkdir()
    stem = source / 'sub-01_space-ACPC_res-2mm_desc-preproc_dwi'
    noise_stem = source / 'sub-01_space-ACPC_res-2mm_stat-std_desc-noise_dwimap'
    files = {
        'dwi_file': stem.with_suffix('.nii.gz'),
        'mask_file': source / 'sub-01_space-ACPC_res-2mm_brain_mask.nii.gz',
        'bval_file': stem.with_suffix('.bval'),
        'bvec_file': stem.with_suffix('.bvec'),
        'noise_map': noise_stem.with_suffix('.nii.gz'),
        'noise_map_json': noise_stem.with_suffix('.json'),
    }
    directions = np.random.default_rng(18).normal(size=(3, 24))
    directions /= np.linalg.norm(directions, axis=0)
    bvecs = np.column_stack((np.zeros((3, 3)), directions))
    bvals = np.r_[np.zeros(3), np.full(24, 1000)]
    signal = 1000 * np.exp(-bvals * (np.array([0.0015, 0.0005, 0.0005]) @ bvecs**2))
    dwi = np.broadcast_to(signal.astype(np.float32), (3, 3, 3, signal.size))
    affine = np.diag([2, 2, 2, 1])
    nb.Nifti1Image(dwi, affine).to_filename(files['dwi_file'])
    nb.Nifti1Image(np.ones((3, 3, 3), dtype=np.uint8), affine).to_filename(files['mask_file'])
    nb.Nifti1Image(np.full((3, 3, 3), 5, dtype=np.float32), affine).to_filename(files['noise_map'])
    np.savetxt(files['bval_file'], bvals[None, :], fmt='%d')
    np.savetxt(files['bvec_file'], bvecs, fmt='%.8f')
    files['noise_map_json'].write_text(
        json.dumps({'Quantity': 'sigma', 'DenoisingMethod': 'svht'})
    )
    return files


def _convert_for_restore(tmp_path, inputs):
    return (
        pe.Node(
            tortoise.TORTOISEConvert(prepare_restore=True, **inputs),
            name='convert',
            base_dir=str(tmp_path),
        )
        .run()
        .outputs
    )


@pytest.fixture
def mock_bmatrix(monkeypatch):
    """Allow the conversion test to run without the TORTOISE binaries."""

    def make_bmat_file(bvals, _bvecs):
        output = Path(bvals).with_suffix('.bmtxt')
        output.touch()
        return str(output)

    monkeypatch.setattr(tortoise, 'make_bmat_file', make_bmat_file)


@pytest.mark.parametrize('denoiser', ['dwidenoise', 'dwidenoise2', 'svht'])
def test_restore_noise_conversion(tmp_path, restore_inputs, mock_bmatrix, denoiser):
    restore_inputs['noise_map_json'].write_text(
        json.dumps({'Quantity': 'sigma', 'DenoisingMethod': denoiser})
    )
    noise = nb.load(restore_inputs['noise_map'])
    sigma = noise.get_fdata()
    sigma[0, 0, 0] = 0
    nb.Nifti1Image(sigma, noise.affine).to_filename(restore_inputs['noise_map'])

    outputs = _convert_for_restore(tmp_path, restore_inputs)
    noise = nb.load(outputs.noise_file)
    assert outputs.noise_file == outputs.dwi_file.removesuffix('.nii') + '_noise.nii'
    assert noise.get_data_dtype() == np.float32
    np.testing.assert_array_equal(noise.get_fdata(), sigma)


@pytest.mark.parametrize(
    ('problem', 'message'),
    [
        ('missing', 'requires a matching QSIPrep noise standard deviation map'),
        ('residual_rms', 'requires Quantity "sigma"'),
        ('stack', 'requires one 3D noise map'),
        ('affine', 'noise map must be on the same grid'),
        ('zero_sigma', 'positive median within the brain mask'),
    ],
)
def test_restore_rejects_invalid_noise(tmp_path, restore_inputs, problem, message):
    noise_file = restore_inputs['noise_map']
    noise = nb.load(noise_file)
    if problem == 'missing':
        restore_inputs.pop('noise_map_json')
    elif problem == 'residual_rms':
        restore_inputs['noise_map_json'].write_text(
            json.dumps({'Quantity': 'residual_rms', 'DenoisingMethod': 'patch2self'})
        )
    elif problem == 'stack':
        data = np.stack([noise.get_fdata()] * 2, axis=-1)
        nb.Nifti1Image(data, noise.affine).to_filename(noise_file)
    elif problem == 'affine':
        nb.Nifti1Image(noise.get_fdata(), np.eye(4)).to_filename(noise_file)
    elif problem == 'zero_sigma':
        nb.Nifti1Image(np.zeros(noise.shape), noise.affine).to_filename(noise_file)

    with pytest.raises(ValueError, match=message):
        tortoise.TORTOISEConvert(prepare_restore=True, **restore_inputs).run(cwd=tmp_path)


@pytest.mark.parametrize('write_cs', [False, True])
def test_restore_estimator_stages_noise_and_collects_outputs(
    tmp_path, restore_inputs, mock_bmatrix, monkeypatch, write_cs
):
    def run_estimate_tensor(self, runtime):
        dwi = Path(self.inputs.in_file)
        assert dwi.parent == Path(runtime.cwd)
        assert dwi.with_suffix('.bmtxt').is_file()
        assert dwi.with_name(dwi.stem + '_noise.nii').is_file()
        assert '--reg_mode RESTORE' in self.cmdline
        assert f'--write_CS {int(write_cs)}' in self.cmdline
        for suffix in ('_L1_DT', '_L1_AM', '_R1_DT', '_R1_AM', '_R1_CS'):
            dwi.with_name(dwi.stem + suffix + '.nii').touch()
        return runtime

    monkeypatch.setattr(tortoise.TORTOISEReconCommandLine, '_run_interface', run_estimate_tensor)
    converted = _convert_for_restore(tmp_path, restore_inputs)
    fit = tortoise.EstimateTensor(
        reg_mode='RESTORE',
        write_cs=write_cs,
        in_file=converted.dwi_file,
        bmtxt_file=converted.bmtxt_file,
        noise_file=converted.noise_file,
        mask=converted.mask_file,
    )
    outputs = pe.Node(fit, name='estimate', base_dir=str(tmp_path)).run().outputs
    assert outputs.dt_file.endswith('_R1_DT.nii')
    assert outputs.am_file.endswith('_R1_AM.nii')
    assert isdefined(outputs.cs_file) == write_cs


@pytest.mark.parametrize('write_cs', [False, True])
def test_restore_workflow_wires_noise_and_mapmri(tmp_path, monkeypatch, write_cs):
    monkeypatch.setattr(config.nipype, 'omp_nthreads', 1)
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path)
    workflow = init_tortoise_estimator_wf(
        {},
        qsirecon_suffix='TORTOISE-RESTORE',
        params={
            'estimate_tensor': {'reg_mode': 'RESTORE', 'write_cs': write_cs},
            'estimate_mapmri': {'map_order': 4},
            'estimate_tensor_separately': True,
        },
    )
    graph = workflow._graph
    get_node = workflow.get_node
    conversion = get_node('tortoise_convert')
    fit = get_node('estimate_tensor')
    assert conversion.inputs.prepare_restore
    assert ('noise_map_json', 'noise_map_json') in graph[get_node('inputnode')][conversion][
        'connect'
    ]
    assert ('noise_file', 'noise_file') in graph[conversion][fit]['connect']
    assert ('dt_file', 'dt_file') in graph[fit][get_node('estimate_mapmri')]['connect']
    assert ('am_file', 'a0_file') in graph[fit][get_node('estimate_mapmri')]['connect']
    assert '[@chang2005restore]' in workflow.visit_desc()
    cs_datasink = get_node('ds_dt_chisq')
    assert (cs_datasink is not None) == write_cs
    assert ('chi-squared image was saved' in workflow.visit_desc()) == write_cs
    if write_cs:
        assert (
            '[@cieslak2021qsiprep]. The RESTORE chi-squared image was saved'
            in workflow.visit_desc()
        )
        assert ('cs_file', 'in_file') in graph[fit][cs_datasink]['connect']
        assert cs_datasink.inputs.model == 'tensor'
        assert cs_datasink.inputs.param == 'chisq'
        assert cs_datasink.inputs.suffix == 'dwimap'


@pytest.mark.parametrize(
    ('problem', 'message'),
    [
        ('missing', 'requires a matching QSIPrep noise standard deviation map and JSON sidecar'),
        ('invalid', 'RESTORE requires Quantity "sigma"'),
        ('ambiguous', 'RESTORE found multiple QSIPrep noise maps'),
    ],
)
def test_restore_warns_about_noise_map_at_build_time(
    tmp_path, restore_inputs, monkeypatch, caplog, problem, message
):
    monkeypatch.setattr(config.nipype, 'omp_nthreads', 1)
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path)
    if problem == 'missing':
        restore_inputs['noise_map_json'].unlink()
    elif problem == 'invalid':
        restore_inputs['noise_map_json'].write_text('{"Quantity": "residual_rms"}')
    else:
        noise_map = restore_inputs['noise_map']
        duplicate = noise_map.with_suffix('')
        nb.load(noise_map).to_filename(duplicate)

    init_tortoise_estimator_wf(
        {'dwi_file': restore_inputs['dwi_file']},
        params={'estimate_tensor': {'reg_mode': 'RESTORE'}},
    )
    assert 'RESTORE input check' in caplog.text
    assert message in caplog.text
    if problem == 'ambiguous':
        assert f'{duplicate}, {noise_map}' in caplog.text
        restore_inputs.pop('noise_map')
        restore_inputs.pop('noise_map_json')
        with pytest.raises(ValueError, match=message):
            tortoise.TORTOISEConvert(prepare_restore=True, **restore_inputs).run(cwd=tmp_path)


@pytest.mark.integration
@pytest.mark.tortoise_recon
def test_restore_with_tortoise_binary(tmp_path, restore_inputs):
    """Check that the staged noise map affects rejection of a corrupted DWI volume."""
    dwi = nb.load(restore_inputs['dwi_file'])
    signal = dwi.get_fdata(dtype=np.float32)
    signal[..., -1] *= 0.2
    nb.Nifti1Image(signal, dwi.affine).to_filename(restore_inputs['dwi_file'])

    tensors = {}
    for sigma in (5, 1000):
        noise = np.full(dwi.shape[:3], sigma, dtype=np.float32)
        noise[0, 0, 0] = 0
        nb.Nifti1Image(noise, dwi.affine).to_filename(restore_inputs['noise_map'])
        work_dir = tmp_path / f'sigma_{sigma}'
        converted = _convert_for_restore(work_dir, restore_inputs)
        fit = tortoise.EstimateTensor(
            reg_mode='RESTORE',
            in_file=converted.dwi_file,
            bmtxt_file=converted.bmtxt_file,
            noise_file=converted.noise_file,
            mask=converted.mask_file,
            num_threads=1,
        )
        outputs = pe.Node(fit, name='estimate', base_dir=str(work_dir)).run().outputs
        assert outputs.dt_file.endswith('_R1_DT.nii')
        assert outputs.am_file.endswith('_R1_AM.nii')
        assert outputs.cs_file.endswith('_R1_CS.nii')
        tensors[sigma] = nb.load(outputs.dt_file).get_fdata()

    expected = np.array([1500, 500, 500, 0, 0, 0])
    np.testing.assert_allclose(tensors[5][1, 1, 1], expected, atol=10, rtol=0)
    np.testing.assert_allclose(tensors[5][0, 0, 0], tensors[5][1, 1, 1], atol=2, rtol=0)
    assert np.linalg.norm(tensors[5][1, 1, 1] - expected) < np.linalg.norm(
        tensors[1000][1, 1, 1] - expected
    )
