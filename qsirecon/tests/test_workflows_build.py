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


def _build_node_names(spec_name, acpc_to_template_xfm):
    """Build a built-in spec for a multi-shell DWI with anatomical data and list its nodes."""
    inputs_dict = {
        'dwi_file': 'sub-01_space-ACPC_desc-preproc_dwi.nii.gz',
        'dwi_metadata': {},
        'shell_scheme': 'multishell',
        'has_qsiprep_anat': True,
        'has_qsiprep_anat_transforms': True,
        'has_qsiprep_5tt_hsvs': True,
        # MPAT needs QSIPrep's tissue probability maps
        'has_qsiprep_probsegs': True,
        'output_space_xfms': [
            {
                'token': 'MNI152NLin2009cAsym',
                'space': 'MNI152NLin2009cAsym',
                'acpc_to_template_xfm': [acpc_to_template_xfm],
                'transform_path': None,
            },
        ],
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

    acpc_to_template_xfm = tmp_path / 'sub-01_from-ACPC_to-MNI152NLin2009cAsym_mode-image_xfm.h5'
    acpc_to_template_xfm.touch()

    monkeypatch.setattr(config.execution, 'skip_odf_reports', False)
    all_nodes = _build_node_names(spec_name, str(acpc_to_template_xfm))

    monkeypatch.setattr(config.execution, 'skip_odf_reports', True)
    nodes_without_reports = _build_node_names(spec_name, str(acpc_to_template_xfm))

    assert nodes_without_reports == {
        node for node in all_nodes if node.split('.')[-1] not in ODF_REPORT_NODES
    }
