"""Tests for qsirecon.workflows.recon.mrtrix."""

import pytest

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
