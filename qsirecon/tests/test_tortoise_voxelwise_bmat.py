"""Tests for the voxelwise b-matrices that TORTOISE estimators read by file name."""

from pathlib import Path

import nibabel as nb
import nipype.pipeline.engine as pe
import numpy as np
import pytest

from qsirecon.interfaces import tortoise

ESTIMATORS = {
    tortoise.EstimateTensor: {'dt_file': '_L1_DT', 'am_file': '_L1_AM'},
    tortoise.EstimateMAPMRI: {'coeffs_file': '_mapmri', 'uvec_file': '_uvec'},
}
AFFINE = np.diag([2, 2, 2, 1])
N_DWI_VOLS = 4


def _write_image(path, n_vols, spatial_shape=(3, 3, 3), affine=AFFINE):
    data = np.zeros((*spatial_shape, n_vols), dtype=np.float32)
    nb.Nifti1Image(data, affine).to_filename(path)


@pytest.fixture
def estimator_inputs(tmp_path):
    """Files named the way TORTOISEConvert writes them, with a voxelwise b-matrix beside them."""
    source = tmp_path / 'source'
    source.mkdir()
    files = {
        'in_file': source / 'sub-01_dwi.nii',
        'bmtxt_file': source / 'sub-01_dwi.bmtxt',
        'voxelwise_bmat_file': source / 'sub-01_dwi_vbmat.nii',
    }
    _write_image(files['in_file'], N_DWI_VOLS)
    files['bmtxt_file'].touch()
    _write_image(files['voxelwise_bmat_file'], 6 * N_DWI_VOLS)

    return {name: str(path) for name, path in files.items()}


@pytest.mark.parametrize('interface', ESTIMATORS)
def test_voxelwise_bmat_flag_in_cmdline(estimator_inputs, interface):
    cmdline = interface(**estimator_inputs).cmdline
    assert ' --use_voxelwise_bmat 1' in cmdline
    # TORTOISE finds the file by name; it is not a command-line argument.
    assert estimator_inputs['voxelwise_bmat_file'] not in cmdline

    estimator_inputs.pop('voxelwise_bmat_file')
    assert '--use_voxelwise_bmat' not in interface(**estimator_inputs).cmdline


@pytest.mark.parametrize('interface', ESTIMATORS)
def test_voxelwise_bmat_staged_beside_input(tmp_path, monkeypatch, estimator_inputs, interface):
    suffixes = ESTIMATORS[interface]

    def run_estimator(self, runtime):
        dwi = Path(self.inputs.in_file)
        assert dwi.parent == Path(runtime.cwd)
        assert dwi.with_name(dwi.stem + '_vbmat.nii').samefile(
            estimator_inputs['voxelwise_bmat_file']
        )
        assert ' --use_voxelwise_bmat 1' in self.cmdline
        for suffix in suffixes.values():
            dwi.with_name(dwi.stem + suffix + '.nii').touch()

        return runtime

    monkeypatch.setattr(tortoise.TORTOISEReconCommandLine, '_run_interface', run_estimator)
    node = pe.Node(interface(**estimator_inputs), name='estimate', base_dir=str(tmp_path))
    outputs = node.run().outputs
    for name, suffix in suffixes.items():
        assert getattr(outputs, name).endswith(suffix + '.nii')


@pytest.mark.parametrize('interface', ESTIMATORS)
@pytest.mark.parametrize('problem', ['misnamed', 'graddev_present'])
def test_voxelwise_bmat_rejected_when_tortoise_would_not_read_it(
    tmp_path, monkeypatch, estimator_inputs, interface, problem
):
    def fail_if_run(self, runtime):
        raise AssertionError('TORTOISE should not run')

    monkeypatch.setattr(tortoise.TORTOISEReconCommandLine, '_run_interface', fail_if_run)
    source = Path(estimator_inputs['in_file']).parent
    if problem == 'misnamed':
        misnamed = source / 'sub-01_vbmat.nii'
        Path(estimator_inputs['voxelwise_bmat_file']).rename(misnamed)
        estimator_inputs['voxelwise_bmat_file'] = str(misnamed)
    else:
        # TORTOISE prefers a gradient deviation file over the voxelwise b-matrices.
        (source / 'sub-01_dwi_graddev.nii').touch()

    with pytest.raises(ValueError, match='TORTOISE reads voxelwise b-matrices'):
        interface(**estimator_inputs).run(cwd=str(tmp_path))


@pytest.mark.parametrize('interface', ESTIMATORS)
@pytest.mark.parametrize(
    ('problem', 'message'),
    [
        ('spatial_shape', r'voxelwise b-matrix image .* has shape \(4, 3, 3, 24\)'),
        ('volumes', r'voxelwise b-matrix image .*\(3, 3, 3, 24\) \(6 per DWI volume\)'),
        ('affine', 'voxelwise b-matrix image .* must be on the same grid'),
        ('graddev_volumes', r'gradient deviation tensor .*\(3, 3, 3, 9\) \(9 volumes\)'),
    ],
)
def test_voxelwise_bmat_rejected_when_off_dwi_grid(
    tmp_path, monkeypatch, estimator_inputs, interface, problem, message
):
    def fail_if_run(self, runtime):
        raise AssertionError('TORTOISE should not run')

    monkeypatch.setattr(tortoise.TORTOISEReconCommandLine, '_run_interface', fail_if_run)
    bmat_file = estimator_inputs['voxelwise_bmat_file']
    if problem == 'spatial_shape':
        _write_image(bmat_file, 6 * N_DWI_VOLS, spatial_shape=(4, 3, 3))
    elif problem == 'volumes':
        # One b-matrix per DWI volume instead of six.
        _write_image(bmat_file, N_DWI_VOLS)
    elif problem == 'affine':
        _write_image(bmat_file, 6 * N_DWI_VOLS, affine=np.diag([2.5, 2.5, 2.5, 1]))
    else:
        Path(bmat_file).unlink()
        graddev_file = estimator_inputs['in_file'].removesuffix('.nii') + '_graddev.nii'
        _write_image(graddev_file, 6 * N_DWI_VOLS)
        estimator_inputs['voxelwise_bmat_file'] = graddev_file

    with pytest.raises(ValueError, match=message):
        interface(**estimator_inputs).run(cwd=str(tmp_path))


@pytest.mark.parametrize('interface', ESTIMATORS)
def test_graddev_accepted(tmp_path, monkeypatch, estimator_inputs, interface):
    suffixes = ESTIMATORS[interface]
    calls = []

    def run_estimator(self, runtime):
        calls.append(self.cmdline)
        dwi = Path(self.inputs.in_file)
        for suffix in suffixes.values():
            Path(runtime.cwd, dwi.stem + suffix + '.nii').touch()

        return runtime

    monkeypatch.setattr(tortoise.TORTOISEReconCommandLine, '_run_interface', run_estimator)
    Path(estimator_inputs['voxelwise_bmat_file']).unlink()
    graddev_file = estimator_inputs['in_file'].removesuffix('.nii') + '_graddev.nii'
    _write_image(graddev_file, 9)
    estimator_inputs['voxelwise_bmat_file'] = graddev_file

    interface(**estimator_inputs).run(cwd=str(tmp_path))
    assert len(calls) == 1
    assert ' --use_voxelwise_bmat 1' in calls[0]


@pytest.mark.integration
@pytest.mark.tortoise_recon
def test_voxelwise_bmat_with_tortoise_binary(tmp_path):
    """Check that EstimateTensor fits with the staged voxelwise b-matrices.

    Doubling every voxelwise b-matrix doubles the b-values TORTOISE fits with,
    so the fitted tensor should halve.
    """
    source = tmp_path / 'source'
    source.mkdir()
    stem = source / 'sub-01_dwi'
    directions = np.random.default_rng(471).normal(size=(3, 24))
    directions /= np.linalg.norm(directions, axis=0)
    bvecs = np.column_stack((np.zeros((3, 2)), directions))
    bvals = np.r_[np.zeros(2), np.full(24, 1000)]
    signal = 1000 * np.exp(-bvals * (np.array([0.0015, 0.0005, 0.0005]) @ bvecs**2))
    affine = np.diag([2, 2, 2, 1])
    dwi = np.broadcast_to(signal.astype(np.float32), (3, 3, 3, signal.size))
    nb.Nifti1Image(dwi, affine).to_filename(f'{stem}.nii.gz')
    mask_file = source / 'sub-01_mask.nii.gz'
    nb.Nifti1Image(np.ones((3, 3, 3), dtype=np.uint8), affine).to_filename(mask_file)
    np.savetxt(f'{stem}.bval', bvals[None, :], fmt='%d')
    np.savetxt(f'{stem}.bvec', bvecs, fmt='%.8f')

    converted = (
        pe.Node(
            tortoise.TORTOISEConvert(
                dwi_file=f'{stem}.nii.gz',
                mask_file=str(mask_file),
                bval_file=f'{stem}.bval',
                bvec_file=f'{stem}.bvec',
            ),
            name='convert',
            base_dir=str(tmp_path),
        )
        .run()
        .outputs
    )
    bmat = np.loadtxt(converted.bmtxt_file)
    assert bmat.shape == (signal.size, 6)
    vbmat_file = converted.dwi_file.removesuffix('.nii') + '_vbmat.nii'
    vbmat = np.broadcast_to(2 * bmat.ravel().astype(np.float32), (3, 3, 3, bmat.size))
    nb.Nifti1Image(vbmat, affine).to_filename(vbmat_file)

    tensors = {}
    for use_vbmat in (False, True):
        fit = tortoise.EstimateTensor(
            in_file=converted.dwi_file,
            bmtxt_file=converted.bmtxt_file,
            mask=converted.mask_file,
            num_threads=1,
        )
        if use_vbmat:
            fit.inputs.voxelwise_bmat_file = vbmat_file

        work_dir = tmp_path / f'vbmat_{use_vbmat}'
        outputs = pe.Node(fit, name='estimate', base_dir=str(work_dir)).run().outputs
        tensors[use_vbmat] = nb.load(outputs.dt_file).get_fdata()[1, 1, 1]

    np.testing.assert_allclose(tensors[False], [1500, 500, 500, 0, 0, 0], atol=10, rtol=0)
    np.testing.assert_allclose(tensors[True], tensors[False] / 2, atol=5, rtol=0)
