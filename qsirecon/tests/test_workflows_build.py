"""Tests for qsirecon.workflows.recon.build_workflow."""

import pytest

from qsirecon import config
from qsirecon.data import load as load_data
from qsirecon.workflows.base import _load_recon_spec
from qsirecon.workflows.recon.build_workflow import init_dwi_recon_workflow

# The ACT-fast specs always fail at build time (see test_act_fast_rejected).
BUILTIN_SPECS = sorted(
    path.stem
    for path in load_data('pipelines').glob('*.yaml')
    if not path.stem.endswith('_ACT-fast')
)

# The nodes that --skip-odf-reports removes.
ODF_REPORT_NODES = {
    'plot_peaks',
    'ds_report_peaks',
    'ds_report_odfs',
    'plot_connectivity',
    'ds_report_connectivity',
}


def _build_node_names(spec_name):
    """Build a built-in spec for a multi-shell DWI with anatomical data and list its nodes."""
    inputs_dict = {
        'dwi_file': 'sub-01_space-ACPC_desc-preproc_dwi.nii.gz',
        'dwi_metadata': {},
        'shell_scheme': 'multishell',
        'has_qsiprep_anat': True,
        'has_qsiprep_anat_transforms': True,
        'has_qsiprep_5tt_hsvs': True,
        'template_output_space': 'MNI152NLin2009cAsym',
    }
    workflow = init_dwi_recon_workflow(
        workflow_spec=_load_recon_spec(spec_name),
        inputs_dict=inputs_dict,
    )
    return set(workflow.list_node_names())


@pytest.mark.parametrize('spec_name', BUILTIN_SPECS)
def test_skip_odf_reports(tmp_path, monkeypatch, spec_name):
    """With --skip-odf-reports, the built-in specs build and lose only their ODF reports."""
    monkeypatch.setattr(config.nipype, 'omp_nthreads', 1)
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path)
    monkeypatch.setattr(config.execution, 'atlases', ['4S156Parcels'])
    monkeypatch.setattr(config.execution, 'sloppy', False)
    # The autotrack workflow reads its bundle names from the DSI Studio installation.
    monkeypatch.setattr(
        'qsirecon.workflows.recon.dsi_studio._get_dsi_studio_bundles',
        lambda *args, **kwargs: ['Association_ArcuateFasciculusL'],
    )

    monkeypatch.setattr(config.execution, 'skip_odf_reports', False)
    all_nodes = _build_node_names(spec_name)

    monkeypatch.setattr(config.execution, 'skip_odf_reports', True)
    nodes_without_reports = _build_node_names(spec_name)

    assert nodes_without_reports == {
        node for node in all_nodes if node.split('.')[-1] not in ODF_REPORT_NODES
    }
