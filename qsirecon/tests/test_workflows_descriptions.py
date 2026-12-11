"""Tests that the methods text of recon workflows reaches the citation boilerplate."""

import ast
from pathlib import Path

import pytest
from niworkflows.engine.workflows import LiterateWorkflow

from qsirecon import config
from qsirecon.workflows import recon

ANAT_STATUS = {'has_qsiprep_anat': True, 'has_qsiprep_probsegs': True}


@pytest.fixture
def builder_config(monkeypatch, tmp_path):
    """Give the workflow builders the config values the CLI would set."""
    monkeypatch.setattr(config.nipype, 'omp_nthreads', 1)
    monkeypatch.setattr(config.nipype, 'memory_gb', None)
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path)


def _build_pyafq():
    from qsirecon.workflows.recon.pyafq import init_pyafq_wf

    return init_pyafq_wf(ANAT_STATUS, name='afq', qsirecon_suffix='PYAFQ', params={})


def _build_mpat():
    from qsirecon.workflows.recon.mpat import init_mpat_wf

    return init_mpat_wf(ANAT_STATUS, name='mpat', qsirecon_suffix='MPAT', params={})


def _build_dsi_studio_connectivity():
    from qsirecon.workflows.recon.dsi_studio import init_dsi_studio_connectivity_wf

    return init_dsi_studio_connectivity_wf({}, name='dsistudio_conn', qsirecon_suffix='DSIStudio')


def _build_dsi_studio_export():
    from qsirecon.workflows.recon.dsi_studio import init_dsi_studio_export_wf

    return init_dsi_studio_export_wf({}, name='dsistudio_export', qsirecon_suffix='DSIStudio')


def _build_global_tractography():
    from qsirecon.workflows.recon.mrtrix import init_global_tractography_wf

    return init_global_tractography_wf({}, name='global_tracking', qsirecon_suffix='MRtrix3')


def _build_mrtrix_tractography():
    from qsirecon.workflows.recon.mrtrix import init_mrtrix_tractography_wf

    return init_mrtrix_tractography_wf(
        {'has_qsiprep_5tt_hsvs': True},
        name='track_ifod2',
        qsirecon_suffix='MRtrix3',
        params={
            'tckgen': {'algorithm': 'iFOD2', 'select': 1e7},
            'use_5tt': True,
            'method_5tt': 'hsvs',
            'use_sift2': True,
        },
    )


def _build_mrtrix_connectivity():
    from qsirecon.workflows.recon.mrtrix import init_mrtrix_connectivity_wf

    return init_mrtrix_connectivity_wf(
        {},
        name='mrtrix_conn',
        qsirecon_suffix='MRtrix3',
        params={'tck2connectome': [{'measure': 'count'}]},
    )


@pytest.mark.parametrize(
    ('builder', 'expected'),
    [
        (_build_pyafq, 'Tractometry was performed with pyAFQ'),
        (_build_mpat, 'Markov probabilistic absorbing tractography'),
        (_build_dsi_studio_connectivity, 'atlasgraph action of DSI Studio'),
        (_build_dsi_studio_export, 'Scalar maps were exported from the DSI Studio fib file'),
        (_build_global_tractography, "MRtrix3's tckglobal command"),
        (
            _build_mrtrix_tractography,
            'with the iFOD2 algorithm, selecting 10,000,000 streamlines.',
        ),
        (_build_mrtrix_connectivity, "MRtrix3's tck2connectome command"),
    ],
)
def test_recon_workflow_desc_reaches_parent(builder_config, builder, expected):
    """A recon workflow's methods text is collected by the workflow that contains it.

    LiterateWorkflow.visit_desc only descends into sub-workflows that are LiterateWorkflows,
    so a plain nipype Workflow drops its description from the citation boilerplate.
    """
    child = builder()
    assert isinstance(child, LiterateWorkflow)
    assert expected in child.__desc__

    parent = LiterateWorkflow(name='recon_wf')
    parent.__desc__ = 'Pipeline description.'
    parent.add_nodes([child])

    desc = parent.visit_desc()
    assert desc.startswith('Pipeline description.')
    assert child.__desc__ in desc
    # Each description starts a new section rather than running into the previous one.
    assert child.__desc__.startswith('\n\n#### ')


def test_mrtrix_tractography_desc_without_options(builder_config):
    """The tractography text still reads as a sentence without ACT, SIFT2 or a count."""
    from qsirecon.workflows.recon.mrtrix import init_mrtrix_tractography_wf

    child = init_mrtrix_tractography_wf(
        {},
        name='track',
        params={'tckgen': {'algorithm': 'SD_Stream'}, 'use_sift2': False},
    )
    assert child.__desc__.endswith(
        "Tractography was performed with MRtrix3's tckgen command [@mrtrix3] "
        'with the SD_Stream algorithm.'
    )


def _plain_workflow_calls(path):
    """Return the line numbers of calls such as ``pe.Workflow(...)`` in a module."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == 'Workflow':
            lines.append(node.lineno)

    return lines


def test_recon_workflows_use_literate_workflow():
    """No recon workflow module builds a plain nipype Workflow, whose text would be dropped."""
    recon_dir = Path(recon.__file__).parent
    offenders = {
        path.name: lines
        for path in sorted(recon_dir.glob('*.py'))
        if (lines := _plain_workflow_calls(path))
    }
    assert not offenders, (
        'Use niworkflows LiterateWorkflow (imported as Workflow) instead of pe.Workflow: '
        f'{offenders}'
    )
