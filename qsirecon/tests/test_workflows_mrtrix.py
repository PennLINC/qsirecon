"""Tests for qsirecon.workflows.recon.mrtrix."""

import pytest
from nipype.interfaces.base import isdefined

from qsirecon import config
from qsirecon.data import load as load_data
from qsirecon.utils.misc import load_yaml
from qsirecon.workflows.recon.mrtrix import (
    init_mrtrix_csd_recon_wf,
    init_mrtrix_tractography_wf,
)


@pytest.fixture
def mrtrix_config(tmp_path, monkeypatch):
    """Set the config values the MRtrix CSD workflow builder reads."""
    monkeypatch.setattr(config.nipype, 'omp_nthreads', 1)
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path)


@pytest.mark.parametrize('shell_scheme', ['singleshell', 'multishell'])
@pytest.mark.parametrize(('normalize', 'orders'), [(True, [8, 4, 0]), (False, [8, 0])])
def test_two_tissue_msmt(mrtrix_config, tmp_path, normalize, orders, shell_scheme):
    """Dhollander estimates three responses, but only WM and CSF reach the fit."""
    params = {
        'response': {'algorithm': 'dhollander', 'fa': 0.1},
        'fod': {'algorithm': 'msmt_csd', 'include_gm': False, 'max_sh': orders},
        'mtnormalize': normalize,
    }
    wf = init_mrtrix_csd_recon_wf(
        {'shell_scheme': shell_scheme}, qsirecon_suffix='MRtrix3', params=params
    )
    assert '@grotheer2022' in wf.visit_desc()
    dwi = tmp_path / 'dwi.mif'
    dwi.touch()
    response = wf.get_node('estimate_response')
    response.inputs.in_file = str(dwi)
    assert '-fa 0.1' in response.interface.cmdline
    assert 'dwi_wm.txt dwi_gm.txt dwi_csf.txt' in response.interface.cmdline
    assert wf.get_node('ds_gm_txt') is not None

    fit = wf.get_node('estimate_fod')
    buffer = wf.get_node('response_buffer')
    assert wf._graph[buffer][fit]['connect'] == [('wm_txt', 'wm_txt'), ('csf_txt', 'csf_txt')]
    fit.inputs.in_file = str(dwi)
    for tissue in ('wm', 'csf'):
        path = tmp_path / f'{tissue}.txt'
        path.write_text('1\n0.5\n0.1\n')
        setattr(fit.inputs, f'{tissue}_txt', str(path))
        assert wf.get_node(f'ds_{tissue}_odf') is not None

    cmd = fit.interface.cmdline
    assert cmd.startswith('dwi2fod ')
    assert ' msmt_csd ' in cmd
    assert wf.get_node('ds_wm_odf').inputs.model == 'msmtcsd'
    assert '-lmax 8,0' in cmd
    assert cmd.endswith(f'{fit.inputs.wm_txt} dwi_wm.mif {fit.inputs.csf_txt} dwi_csf.mif')
    outputs = fit.interface._list_outputs()
    assert not isdefined(outputs['gm_odf'])
    assert not isdefined(outputs['gm_odf_metadata'])
    assert outputs['csf_odf_metadata']['ResponseFunction']['Coefficients'] == [[1], [0.5], [0.1]]
    for tissue, degree in [('wm', 8), ('csf', 0)]:
        encoding = outputs[f'{tissue}_odf_metadata']['OrientationEncoding']
        assert encoding['SphericalHarmonicDegree'] == degree
    assert wf.get_node('ds_gm_odf') is None

    source = fit
    if normalize:
        source = wf.get_node('intensity_norm')
        assert wf._graph[fit][source]['connect'] == [('wm_odf', 'wm_odf'), ('csf_odf', 'csf_odf')]
        source.inputs.wm_odf = 'wm.mif'
        source.inputs.csf_odf = 'csf.mif'
        source.inputs.mask_file = str(dwi)
        assert 'wm.mif wm_mtnorm.mif csf.mif csf_mtnorm.mif' in source.interface.cmdline

    connections = wf._graph[source][wf.get_node('outputnode')]['connect']
    fields = {dest: src for src, dest in connections}
    assert fields['fod_sh_mif'] == fields['wm_odf'] == ('wm_normed_odf' if normalize else 'wm_odf')
    assert 'csf_odf' in fields
    assert 'gm_odf' not in fields


@pytest.mark.parametrize(('fa', 'include_gm'), [(0.1, True), (0.15, False), (None, False)])
def test_msmt_infant_citation_requires_both_settings(mrtrix_config, fa, include_gm):
    params = {
        'response': {} if fa is None else {'fa': fa},
        'fod': {'algorithm': 'msmt_csd', 'include_gm': include_gm},
    }
    wf = init_mrtrix_csd_recon_wf({}, params=params)
    assert '@grotheer2022' not in wf.visit_desc()


def test_msmt_defaults(mrtrix_config, tmp_path):
    """Unmodified multi-shell specs still use the default FA threshold and fit GM."""
    spec = load_yaml(load_data('pipelines/mrtrix_multishell_msmt_noACT.yaml'))
    wf = init_mrtrix_csd_recon_wf(
        {}, qsirecon_suffix='MRtrix3', params=spec['nodes'][0]['parameters']
    )
    dwi = tmp_path / 'dwi.mif'
    dwi.touch()
    response = wf.get_node('estimate_response')
    response.inputs.in_file = str(dwi)
    assert '-fa' not in response.interface.cmdline
    assert wf.get_node('ds_gm_odf') is not None
    fit = wf.get_node('estimate_fod')
    assert ('gm_txt', 'gm_txt') in wf._graph[wf.get_node('response_buffer')][fit]['connect']
    assert ('gm_odf', 'gm_odf') in wf._graph[fit][wf.get_node('intensity_norm')]['connect']
    fit.inputs.in_file = str(dwi)
    for tissue in ('wm', 'gm', 'csf'):
        path = tmp_path / f'{tissue}.txt'
        path.write_text('1\n0.5\n0.1\n')
        setattr(fit.inputs, f'{tissue}_txt', str(path))
    assert '-lmax 8,0,0' in fit.interface.cmdline
    outputs = fit.interface._list_outputs()
    for tissue, degree in [('wm', 8), ('gm', 0), ('csf', 0)]:
        encoding = outputs[f'{tissue}_odf_metadata']['OrientationEncoding']
        assert encoding['SphericalHarmonicDegree'] == degree


def test_precomputed_two_tissue_msmt(mrtrix_config, tmp_path):
    """Precomputed two-tissue MSMT-CSD does not require a GM file."""
    response = {'algorithm': 'precomputed'}
    for tissue in ('wm', 'csf'):
        path = tmp_path / f'{tissue}.txt'
        path.touch()
        response[f'{tissue}_txt'] = str(path)
    params = {'response': response, 'fod': {'algorithm': 'msmt_csd', 'include_gm': False}}
    wf = init_mrtrix_csd_recon_wf({}, qsirecon_suffix='MRtrix3', params=params)
    assert wf.get_node('ds_gm_txt') is None
    outputs = wf.get_node('load_response_functions').interface.run(cwd=str(tmp_path)).outputs
    assert not isdefined(outputs.gm_txt)
    assert outputs.csf_txt == response['csf_txt']
    del response['csf_txt']
    with pytest.raises(ValueError, match='require "csf_txt"'):
        init_mrtrix_csd_recon_wf({}, params=params)


@pytest.mark.parametrize('algorithm', ['ss3t', 'csd'])
def test_disable_gm_requires_msmt(mrtrix_config, algorithm):
    with pytest.raises(ValueError, match='requires the msmt_csd algorithm'):
        init_mrtrix_csd_recon_wf({}, params={'fod': {'algorithm': algorithm, 'include_gm': False}})


def test_fa_requires_dhollander(mrtrix_config):
    with pytest.raises(ValueError, match='fa is only supported for dhollander'):
        init_mrtrix_csd_recon_wf({}, params={'response': {'algorithm': 'precomputed', 'fa': 0.1}})


def _build_precomputed_wf(fod_algorithm, response):
    params = {
        'fod': {'algorithm': fod_algorithm},
        'response': {'algorithm': 'precomputed', **response},
    }
    return init_mrtrix_csd_recon_wf(
        {'has_qsiprep_anat_transforms': False},
        name='csd',
        qsirecon_suffix='MRtrix3',
        params=params,
    )


def test_precomputed_single_tissue_needs_only_wm(mrtrix_config):
    """Single-tissue CSD with a precomputed WM response does not ask for GM or CSF files."""
    wf = _build_precomputed_wf('csd', {'wm_txt': '/responses/wm.txt'})

    loader = wf.get_node('load_response_functions')
    assert loader.inputs.using_multitissue is False
    assert loader.inputs.wm_file == '/responses/wm.txt'

    # There are no GM or CSF responses to write out.
    assert wf.get_node('ds_wm_txt') is not None
    assert wf.get_node('ds_gm_txt') is None
    assert wf.get_node('ds_csf_txt') is None


def test_single_shell_response_metadata(mrtrix_config, tmp_path):
    """Infer the WM harmonic degree from one row of coefficients when max_sh is unset."""
    wm_txt = tmp_path / 'wm.txt'
    wm_txt.write_text('500 -200 60 -10 2\n')
    dwi = tmp_path / 'dwi.mif'
    dwi.touch()
    wf = _build_precomputed_wf('csd', {'wm_txt': str(wm_txt)})
    fit = wf.get_node('estimate_fod')
    fit.inputs.in_file = str(dwi)
    fit.inputs.wm_txt = str(wm_txt)
    metadata = fit.interface._list_outputs()['wm_odf_metadata']
    assert metadata['OrientationEncoding']['SphericalHarmonicDegree'] == 8
    assert metadata['ResponseFunction']['Coefficients'] == [[500, -200, 60, -10, 2]]


def test_precomputed_multi_tissue_needs_all_tissues(mrtrix_config):
    """Multi-tissue CSD with a precomputed response fails at build time without GM and CSF."""
    with pytest.raises(ValueError, match='require "gm_txt"'):
        _build_precomputed_wf('msmt_csd', {'wm_txt': '/responses/wm.txt'})

    wf = _build_precomputed_wf(
        'msmt_csd',
        {
            'wm_txt': '/responses/wm.txt',
            'gm_txt': '/responses/gm.txt',
            'csf_txt': '/responses/csf.txt',
        },
    )
    loader = wf.get_node('load_response_functions')
    assert loader.inputs.using_multitissue is True
    assert wf.get_node('ds_gm_txt') is not None
    assert wf.get_node('ds_csf_txt') is not None


@pytest.mark.parametrize('has_anat', [True, False])
def test_peaks_report_anatomical_underlay(mrtrix_config, monkeypatch, has_anat):
    """The peaks report shows the anatomical image only when QSIPrep provided one."""
    monkeypatch.setattr(config.execution, 'skip_odf_reports', False)
    wf = init_mrtrix_csd_recon_wf(
        {'has_qsiprep_anat': has_anat, 'has_qsiprep_anat_transforms': False},
        name='csd',
        qsirecon_suffix='MRtrix3',
        params={
            'fod': {'algorithm': 'csd'},
            'response': {'algorithm': 'precomputed', 'wm_txt': '/responses/wm.txt'},
        },
    )
    inputnode = wf.get_node('inputnode')
    plot_peaks = wf.get_node('plot_peaks')
    connections = wf._graph.get_edge_data(inputnode, plot_peaks)['connect']
    anat_connections = {
        ('acpc_preproc', 'anat_file'),
        ('acpc_brain_mask', 'anat_mask_file'),
    }
    assert anat_connections.issubset(connections) is has_anat


def test_precomputed_relative_path_rejected(mrtrix_config):
    """Relative precomputed response paths fail at build time."""
    with pytest.raises(ValueError, match='must be an absolute path'):
        _build_precomputed_wf('csd', {'wm_txt': 'wm.txt'})


def _build_tractography_wf(spec_name, has_5tt):
    """Build the tractography node of a built-in recon spec."""
    spec = load_yaml(load_data(f'pipelines/{spec_name}.yaml'))
    (node_spec,) = [node for node in spec['nodes'] if node['action'] == 'tractography']
    return init_mrtrix_tractography_wf(
        {'has_qsiprep_5tt_hsvs': has_5tt},
        name=node_spec['name'],
        qsirecon_suffix=node_spec['qsirecon_suffix'],
        params=node_spec['parameters'],
    )


def _act_connected(wf, node_name):
    """Check whether the inputnode's HSVS 5tt image is connected to a node's act_file."""
    edge = wf._graph.get_edge_data(wf.get_node('inputnode'), wf.get_node(node_name))
    return ('qsiprep_5tt_hsvs', 'act_file') in edge['connect']


@pytest.mark.parametrize(
    'spec_name',
    ['mrtrix_multishell_msmt_ACT-fast', 'mrtrix_singleshell_ss3t_ACT-fast'],
)
@pytest.mark.parametrize('has_5tt', [True, False])
def test_act_fast_rejected(mrtrix_config, spec_name, has_5tt):
    """ACT-fast specs fail at build time instead of running without ACT (#447)."""
    with pytest.raises(ValueError, match=r'ACT-hsvs.*method_5tt: hsvs'):
        _build_tractography_wf(spec_name, has_5tt=has_5tt)


@pytest.mark.parametrize(
    'spec_name',
    [
        'mrtrix_multishell_msmt_ACT-hsvs',
        'mrtrix_singleshell_ss3t_ACT-hsvs',
        'csdsi_3dshore',
    ],
)
def test_act_hsvs_requires_5tt(mrtrix_config, spec_name):
    """ACT specs request a 5tt image, use it, and fail at build time without it (#447)."""
    spec = load_yaml(load_data(f'pipelines/{spec_name}.yaml'))
    assert spec['anatomical'] == ['mrtrix_5tt_hsvs']

    wf = _build_tractography_wf(spec_name, has_5tt=True)
    assert _act_connected(wf, 'tractography')
    assert _act_connected(wf, 'tck_sift2')

    with pytest.raises(ValueError, match='no HSVS 5tt image'):
        _build_tractography_wf(spec_name, has_5tt=False)


def test_no_act_without_5tt(mrtrix_config):
    """Tractography without ACT does not need a 5tt image."""
    wf = _build_tractography_wf('mrtrix_multishell_msmt_noACT', has_5tt=False)
    assert not _act_connected(wf, 'tractography')
    assert not _act_connected(wf, 'tck_sift2')
