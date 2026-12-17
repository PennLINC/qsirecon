"""Tests for qsirecon.workflows.base."""

import json
from pathlib import Path

import pytest
from bids.layout import BIDSLayout
from niworkflows.utils.testing import generate_bids_skeleton

from qsirecon import config
from qsirecon.utils.bids import get_iterable_dwis_and_anats
from qsirecon.workflows.base import init_single_subject_recon_wf

TEMPLATE = 'MNI152NLin2009cAsym'
ATLAS = 'Test'


def _session(label):
    """Describe a session with its own DWI, anatomical image and template transforms."""
    dwi = {'space': 'ACPC', 'desc': 'preproc', 'suffix': 'dwi'}
    xfm = {'mode': 'image', 'suffix': 'xfm', 'extension': '.h5'}
    return {
        'session': label,
        'anat': [
            {'space': 'ACPC', 'desc': 'preproc', 'suffix': 'T1w', 'extension': '.nii.gz'},
            {'space': 'ACPC', 'desc': 'brain', 'suffix': 'mask', 'extension': '.nii.gz'},
            {'from': 'ACPC', 'to': TEMPLATE, **xfm},
            {'from': TEMPLATE, 'to': 'ACPC', **xfm},
        ],
        'dwi': [
            {**dwi, 'extension': '.nii.gz'},
            {**dwi, 'extension': '.bval'},
            {**dwi, 'extension': '.bvec'},
        ],
    }


def _write_atlas_dataset(root):
    """Write a BIDS-Atlas dataset with one atlas, whose image is empty."""
    atlas_dir = root / f'tpl-{TEMPLATE}'
    atlas_dir.mkdir(parents=True)
    description = {'Name': 'Test atlases', 'BIDSVersion': '1.9.0', 'DatasetType': 'derivative'}
    (root / 'dataset_description.json').write_text(json.dumps(description))
    stem = f'tpl-{TEMPLATE}_atlas-{ATLAS}_dseg'
    (atlas_dir / f'{stem}.nii.gz').touch()
    (atlas_dir / f'{stem}.tsv').write_text('index\tname\n1\tone\n2\ttwo\n')


@pytest.fixture
def two_session_config(tmp_path, monkeypatch):
    """Configure a run with atlases for a subject with session-level anatomical images."""
    bids_dir = tmp_path / 'bids'
    generate_bids_skeleton(str(bids_dir), {'01': [_session('A'), _session('B')]})
    for bval_file in bids_dir.rglob('*.bval'):
        bval_file.write_text(' '.join(['0'] * 2 + ['1000'] * 30))

    _write_atlas_dataset(tmp_path / 'atlases')

    layout = BIDSLayout(bids_dir, validate=False, config=['bids', 'derivatives'])
    monkeypatch.setattr(config.execution, 'layout', layout)
    monkeypatch.setattr(
        config.execution,
        'processing_list',
        get_iterable_dwis_and_anats(layout=layout),
    )
    monkeypatch.setattr(config.execution, 'atlases', [ATLAS])
    monkeypatch.setattr(config.execution, 'datasets', {'testatlases': tmp_path / 'atlases'})
    monkeypatch.setattr(config.execution, 'bids_filters', None)
    monkeypatch.setattr(config.execution, 'output_dir', tmp_path / 'out')
    monkeypatch.setattr(config.execution, 'fs_subjects_dir', None)
    monkeypatch.setattr(config.nipype, 'omp_nthreads', 1)
    monkeypatch.setattr(config.workflow, 'b0_threshold', 100)
    monkeypatch.setattr(config.workflow, 'output_spaces', None)
    monkeypatch.setattr(config.workflow, 'qsirecon_suffixes', ['FSL'])
    monkeypatch.setattr(config.workflow, 'recon_spec', 'reorient_fslstd')


def test_atlases_are_warped_with_their_own_sessions_transform(two_session_config):
    """Each DWI's atlases are warped with the transform from the DWI's own session.

    The atlas configs hold the template-to-anatomical transforms, so using one session's
    configs for another session's DWI would misalign the atlases without an error.
    """
    wf = init_single_subject_recon_wf(subject_id='01')

    transforms = {}
    for session in ('A', 'B'):
        warp_atlases = wf.get_node(
            f'sub_01_ses_{session}_space_ACPC_desc_preproc_dwi_specific_anat_wf'
            '.warp_atlases_wf.warp_atlases'
        )
        transforms[session] = [
            [Path(xfm).name for xfm in atlas_xfms] for atlas_xfms in warp_atlases.inputs.transforms
        ]

    assert transforms == {
        session: [[f'sub-01_ses-{session}_from-{TEMPLATE}_to-ACPC_mode-image_xfm.h5']]
        for session in ('A', 'B')
    }
