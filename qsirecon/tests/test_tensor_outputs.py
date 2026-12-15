"""Unit tests for non-scalar diffusion tensor outputs across TORTOISE, DIPY DKI, and DSI Studio."""

import os

from qsirecon import config
from qsirecon.interfaces.recon_scalars import (
    DIPYDKIReconScalars,
    DSIStudioReconScalars,
    TORTOISEReconScalars,
)
from qsirecon.interfaces.tortoise import ComputeDECMap, ComputeEigVecImage
from qsirecon.workflows.recon.build_workflow import init_dwi_recon_workflow
from qsirecon.workflows.recon.dipy import init_dipy_dki_recon_wf
from qsirecon.workflows.recon.dsi_studio import init_dsi_studio_export_wf
from qsirecon.workflows.recon.tortoise import init_tortoise_estimator_wf


def test_tortoise_dec_and_eigvec_interfaces(tmp_path, monkeypatch):
    """ComputeDECMap and ComputeEigVecImage format commands and discover outputs correctly."""
    dt_file = tmp_path / 'sub-01_dwi_L1_DT.nii'
    am_file = tmp_path / 'sub-01_dwi_L1_AM.nii'
    dt_file.touch()
    am_file.touch()

    dec = ComputeDECMap(in_file=str(dt_file), am_file=str(am_file))
    assert f'--input_tensor {dt_file}' in dec.cmdline
    assert str(am_file) not in dec.cmdline

    dec_fa = ComputeDECMap(in_file=str(dt_file), am_file=str(am_file), use_fa=True)
    assert '--useFA 1' in dec_fa.cmdline

    eigvec = ComputeEigVecImage(in_file=str(dt_file))
    assert eigvec.cmdline == f'ComputeEigVecImage {dt_file}'

    # Verify _list_outputs finds the expected suffixed files in cwd
    monkeypatch.chdir(tmp_path)
    dec_out = tmp_path / 'sub-01_dwi_L1_DT_DEC.nii'
    evec_out = tmp_path / 'sub-01_dwi_L1_DT_EVEC.nii'
    eval_out = tmp_path / 'sub-01_dwi_L1_DT_EVAL.nii'
    dec_out.touch()
    evec_out.touch()
    eval_out.touch()

    assert dec._list_outputs()['dec_file'] == os.path.abspath(dec_out)
    eig_outputs = eigvec._list_outputs()
    assert eig_outputs['evec_file'] == os.path.abspath(evec_out)
    assert eig_outputs['eval_file'] == os.path.abspath(eval_out)


def test_tortoise_tensor_datasinks_excluded_from_recon_scalars(tmp_path, monkeypatch):
    """TORTOISE writes tensor, DEC, evec, and eval via DerivativesDataSink, not ReconScalars."""
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path / 'out')
    monkeypatch.setattr(config.nipype, 'omp_nthreads', 2)

    wf = init_tortoise_estimator_wf(
        inputs_dict={'dwi_metadata': {}},
        name='tortoise_dt',
        qsirecon_suffix='TORTOISE',
        params={'estimate_tensor': {'bval_cutoff': 2400}},
    )

    expected = {
        'ds_dt_tensor': 'tensor',
        'ds_dt_dec': 'dec',
        'ds_dt_evec': 'evec',
        'ds_dt_eval': 'eval',
    }
    for node_name, param in expected.items():
        ds_node = wf.get_node(node_name)
        assert ds_node is not None
        assert ds_node.inputs.model == 'tensor'
        assert ds_node.inputs.param == param
        assert ds_node.inputs.suffix == 'dwimap'
        assert ds_node.inputs.datatype == 'dwi'
        assert ds_node.inputs.extension == 'nii.gz'
        assert ds_node.inputs.compress == [True]
        assert ds_node.inputs.base_directory.endswith('qsirecon-TORTOISE')

    # None of these non-scalar outputs should be in TORTOISEReconScalars
    for key in ('dt_file', 'dec_file', 'evec_file', 'eval_file'):
        assert key not in TORTOISEReconScalars.scalar_metadata

    # MAPMRI-only TORTOISE workflow should not create tensor datasinks
    wf_mapmri = init_tortoise_estimator_wf(
        inputs_dict={'dwi_metadata': {}},
        name='tortoise_mapmri',
        qsirecon_suffix='TORTOISE',
        params={'estimate_mapmri': {'map_order': 4}},
    )
    for node_name in expected:
        assert wf_mapmri.get_node(node_name) is None


def test_dipy_dki_tensor_datasinks_excluded_from_recon_scalars(tmp_path, monkeypatch):
    """DIPY DKI writes tensor, DEC, evec, eval, and kt via DerivativesDataSink, not scalars."""
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path / 'out')

    wf = init_dipy_dki_recon_wf(
        inputs_dict={'dwi_metadata': {}},
        name='dipy_dki',
        qsirecon_suffix='DKI',
        params={'write_fibgz': False, 'write_mif': False},
    )

    expected = {
        'ds_dki_tensor': 'tensor',
        'ds_dki_dec': 'dec',
        'ds_dki_evec': 'evec',
        'ds_dki_eval': 'eval',
        'ds_dki_kt': 'kt',
    }
    for node_name, param in expected.items():
        ds_node = wf.get_node(node_name)
        assert ds_node is not None
        assert ds_node.inputs.model == 'dki'
        assert ds_node.inputs.param == param
        assert ds_node.inputs.suffix == 'dwimap'
        assert ds_node.inputs.datatype == 'dwi'
        assert ds_node.inputs.extension == 'nii.gz'
        assert ds_node.inputs.compress == [True]
        assert ds_node.inputs.base_directory.endswith('qsirecon-DKI')

    for key in ('tensor', 'colorFA', 'dec', 'evecs', 'evals', 'kt'):
        assert key not in DIPYDKIReconScalars.scalar_metadata


def test_dsi_studio_tensor_components_excluded_from_recon_scalars(tmp_path, monkeypatch):
    """DSI Studio writes txx..tzz via DerivativesDataSink, not DSIStudioReconScalars."""
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path / 'out')

    wf = init_dsi_studio_export_wf(
        inputs_dict={'shell_scheme': 'multishell'},
        name='dsi_studio_export',
        qsirecon_suffix='DSIStudio',
    )

    tensor_names = ('txx', 'txy', 'txz', 'tyy', 'tyz', 'tzz')
    for tensor_name in tensor_names:
        assert f'{tensor_name}_file' not in DSIStudioReconScalars.scalar_metadata
        ds_node = wf.get_node(f'ds_tensor_{tensor_name}')
        assert ds_node is not None
        assert ds_node.inputs.model == 'tensor'
        assert ds_node.inputs.param == tensor_name
        assert ds_node.inputs.suffix == 'dwimap'
        assert ds_node.inputs.datatype == 'dwi'
        assert ds_node.inputs.extension == 'nii.gz'
        assert ds_node.inputs.compress == [True]
        assert ds_node.inputs.base_directory.endswith('qsirecon-DSIStudio')

    # Verify recon_scalars has no incoming edges from fix_txx..fix_tzz
    recon_scalars_node = wf.get_node('recon_scalars')
    in_edges = list(wf._graph.in_edges(recon_scalars_node))
    upstream_names = {src.name for src, _ in in_edges}
    for tensor_name in tensor_names:
        assert f'fix_{tensor_name}' not in upstream_names
    assert 'fix_dti_fa' in upstream_names


def test_build_workflow_connects_source_file_to_tensor_datasinks(tmp_path, monkeypatch):
    """init_dwi_recon_workflow connects inputnode.dwi_file to all new tensor datasinks."""
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path / 'out')
    monkeypatch.setattr(config.nipype, 'omp_nthreads', 2)

    spec = {
        'name': 'tensor_test',
        'space': 'T1w',
        'anatomical': [],
        'nodes': [
            {
                'name': 'tortoise_dt',
                'software': 'TORTOISE',
                'action': 'estimate',
                'input': 'qsirecon',
                'qsirecon_suffix': 'TORTOISE',
                'parameters': {'estimate_tensor': {'bval_cutoff': 2400}},
            },
            {
                'name': 'dipy_dki',
                'software': 'Dipy',
                'action': 'DKI_reconstruction',
                'input': 'qsirecon',
                'qsirecon_suffix': 'DKI',
                'parameters': {'write_fibgz': False, 'write_mif': False},
            },
            {
                'name': 'dsistudio_gqi',
                'software': 'DSI Studio',
                'action': 'reconstruction',
                'input': 'qsirecon',
                'qsirecon_suffix': 'DSIStudio',
            },
            {
                'name': 'gqi_scalars',
                'software': 'DSI Studio',
                'action': 'export',
                'input': 'dsistudio_gqi',
                'qsirecon_suffix': 'DSIStudio',
            },
        ],
    }
    wf = init_dwi_recon_workflow(
        workflow_spec=spec,
        inputs_dict={'dwi_metadata': {}, 'shell_scheme': 'multishell'},
    )
    inputnode = wf.get_node('inputnode')
    connected_to_dwi = {
        dst.fullname
        for _, dst, data in wf._graph.out_edges(inputnode, data=True)
        if ('dwi_file', 'source_file') in data.get('connect', [])
    }

    expected_nodes = [
        'tortoise_dt.ds_dt_tensor',
        'tortoise_dt.ds_dt_dec',
        'tortoise_dt.ds_dt_evec',
        'tortoise_dt.ds_dt_eval',
        'dipy_dki.ds_dki_tensor',
        'dipy_dki.ds_dki_dec',
        'dipy_dki.ds_dki_evec',
        'dipy_dki.ds_dki_eval',
        'dipy_dki.ds_dki_kt',
        'gqi_scalars.ds_tensor_txx',
        'gqi_scalars.ds_tensor_txy',
        'gqi_scalars.ds_tensor_txz',
        'gqi_scalars.ds_tensor_tyy',
        'gqi_scalars.ds_tensor_tyz',
        'gqi_scalars.ds_tensor_tzz',
    ]
    for fullname in expected_nodes:
        assert fullname in connected_to_dwi


def test_kurtosis_reconstruction_saves_tensor_outputs(tmp_path, monkeypatch):
    """KurtosisReconstruction writes 4D evecs (9), evals (3), and kt (15) NIfTIs."""
    from types import SimpleNamespace

    import nibabel as nb
    import numpy as np

    from qsirecon.interfaces.dipy import KurtosisReconstruction

    shape = (3, 3, 3)
    dwi_file = tmp_path / 'sub-01_dwi.nii.gz'
    mask_file = tmp_path / 'sub-01_mask.nii.gz'
    bval_file = tmp_path / 'sub-01_dwi.bval'
    bvec_file = tmp_path / 'sub-01_dwi.bvec'
    nb.Nifti1Image(np.ones((*shape, 4), dtype=np.float32), np.eye(4)).to_filename(dwi_file)
    nb.Nifti1Image(np.ones(shape, dtype=np.uint8), np.eye(4)).to_filename(mask_file)
    bval_file.write_text('0 1000 1000 2000\n')
    bvec_file.write_text('0 1 0 0\n0 0 1 0\n0 0 0 1\n')

    fake_fit = SimpleNamespace(
        lower_triangular=lambda: np.ones((*shape, 6), dtype=np.float32),
        evecs=np.ones((*shape, 3, 3), dtype=np.float32),
        evals=np.ones((*shape, 3), dtype=np.float32),
        kt=np.ones((*shape, 15), dtype=np.float32),
        ad=np.ones(shape, dtype=np.float32),
        color_fa=np.ones((*shape, 3), dtype=np.float32),
        fa=np.ones(shape, dtype=np.float32),
        kfa=np.ones(shape, dtype=np.float32),
        linearity=np.ones(shape, dtype=np.float32),
        md=np.ones(shape, dtype=np.float32),
        planarity=np.ones(shape, dtype=np.float32),
        rd=np.ones(shape, dtype=np.float32),
        sphericity=np.ones(shape, dtype=np.float32),
        mk=lambda min_kurtosis=0, max_kurtosis=3: np.ones(shape, dtype=np.float32),
        ak=lambda min_kurtosis=0, max_kurtosis=3: np.ones(shape, dtype=np.float32),
        rk=lambda min_kurtosis=0, max_kurtosis=3: np.ones(shape, dtype=np.float32),
        mkt=lambda min_kurtosis=0, max_kurtosis=3: np.ones(shape, dtype=np.float32),
    )
    monkeypatch.setattr(
        'qsirecon.interfaces.dipy.dki.DiffusionKurtosisModel',
        lambda gtab: SimpleNamespace(fit=lambda data, mask=None: fake_fit),
    )
    monkeypatch.chdir(tmp_path)

    res = KurtosisReconstruction(
        dwi_file=str(dwi_file),
        bval_file=str(bval_file),
        bvec_file=str(bvec_file),
        mask_file=str(mask_file),
        write_fibgz=False,
        write_mif=False,
    ).run()

    assert nb.load(res.outputs.evecs).shape == (*shape, 9)
    assert nb.load(res.outputs.evals).shape == (*shape, 3)
    assert nb.load(res.outputs.kt).shape == (*shape, 15)
