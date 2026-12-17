"""Tests for choosing which preprocessed DWI each template-space output is made from.

QSIPrep can write one DWI at several resolutions. Each template grid must be made from one
of them only: the one with the highest resolution, or among equal resolutions, the first
file name in alphabetical order.
"""

from types import SimpleNamespace

import nibabel as nb
import numpy as np

from qsirecon.interfaces.reports import SubjectSummary
from qsirecon.utils.spaces import (
    assign_template_sources,
    describe_template_decision,
    describe_template_output,
)
from qsirecon.workflows.base import _plan_template_sources

XFM = ['from-ACPC_to-MNI152NLin2009cAsym_mode-image_xfm.h5']
PREFIX = 'sub-01_ses-1_acq-multi_space-ACPC'


def _dwi_name(res):
    return f'{PREFIX}_res-{res}_desc-preproc_dwi.nii.gz'


def _space(token, space='MNI152NLin2009cAsym'):
    return {'token': token, 'space': space, 'acpc_to_template_xfm': XFM, 'transform_path': None}


def _dwi(res, zooms, tokens, group='multi'):
    return {
        'path': f'/data/sub-01/ses-1/dwi/{_dwi_name(res)}',
        'group': group,
        'zooms': zooms,
        'output_space_xfms': [_space(token) for token in tokens],
    }


def _kept(plans, res):
    """The (token, res entity) of the outputs a DWI makes."""
    path = f'/data/sub-01/ses-1/dwi/{_dwi_name(res)}'
    return [(entry['token'], entry['res']) for entry in plans[path]['output_space_xfms']]


def _skipped(plans, res):
    path = f'/data/sub-01/ses-1/dwi/{_dwi_name(res)}'
    return plans[path]['template_map_skipped']


def test_requested_resolution_is_made_from_the_highest_resolution_input():
    """Three resolutions of one DWI, one requested template resolution: one input makes it."""
    token = 'MNI152NLin2009cAsym:res-2mm'
    plans, decisions = assign_template_sources(
        [
            _dwi('2mm', (2.0, 2.0, 2.0), [token]),
            _dwi('nativemin', (1.7, 1.7, 1.7), [token]),
            _dwi('nativemax', (1.70001, 1.7, 1.7), [token]),
        ]
    )

    # nativemin and nativemax have the same voxel size, so the alphabetical order decides
    assert _kept(plans, 'nativemax') == [(token, '2mm')]
    assert _kept(plans, 'nativemin') == []
    assert _kept(plans, '2mm') == []

    expected_reason = (
        'it comes first in alphabetical order among the inputs with the highest resolution '
        '(1.7 mm isotropic voxels)'
    )
    for res in ('nativemin', '2mm'):
        assert _skipped(plans, res) == [
            {
                'output': 'space-MNI152NLin2009cAsym_res-2mm',
                'source': _dwi_name('nativemax'),
                'reason': expected_reason,
            }
        ]

    assert decisions == [
        {
            'output': 'space-MNI152NLin2009cAsym_res-2mm',
            'chosen': _dwi_name('nativemax'),
            'chosen_token': token,
            'skipped': [_dwi_name('nativemin'), _dwi_name('2mm')],
            'duplicate_requests': [],
            'reason': expected_reason,
        }
    ]
    assert describe_template_decision(decisions[0]) == (
        f'space-MNI152NLin2009cAsym_res-2mm maps are made from {_dwi_name("nativemax")} '
        f'only, because {expected_reason}. They are not made from '
        f'{_dwi_name("nativemin")}, {_dwi_name("2mm")}, which would give the same output.'
    )


def test_smaller_voxels_win_over_the_alphabet():
    """The highest resolution is chosen even when its name sorts last."""
    token = 'MNI152NLin2009cAsym:res-1'
    plans, decisions = assign_template_sources(
        [
            _dwi('2mm', (2.0, 2.0, 2.0), [token]),
            _dwi('xfine', (1.25, 1.25, 1.25), [token]),
        ]
    )
    assert _kept(plans, 'xfine') == [(token, '1')]
    assert _kept(plans, '2mm') == []
    assert decisions[0]['reason'] == (
        'it is the input with the highest resolution (1.25 mm isotropic voxels)'
    )


def test_anisotropic_input_is_compared_by_voxel_volume():
    """1.5 x 1.5 x 3 mm voxels (6.75 mm^3) are smaller than 2 mm isotropic ones (8 mm^3)."""
    token = 'MNI152NLin2009cAsym:res-2mm'
    plans, _ = assign_template_sources(
        [
            _dwi('2mm', (2.0, 2.0, 2.0), [token]),
            _dwi('native', (1.5, 1.5, 3.0), [token]),
        ]
    )
    assert _kept(plans, 'native') == [(token, '2mm')]
    assert _kept(plans, '2mm') == []


def test_space_without_resolution_keeps_one_grid_per_voxel_size():
    """Without a resolution, each voxel size makes its own grid, named with that size."""
    token = 'MNI152NLin2009cAsym'
    plans, decisions = assign_template_sources(
        [
            _dwi('nativemin', (1.7, 1.7, 1.7), [token]),
            _dwi('2mm', (2.0, 2.0, 2.0), [token]),
            # The smallest dimension of an anisotropic voxel, made isotropic
            _dwi('native', (1.5, 1.5, 3.0), [token]),
        ]
    )
    assert decisions == []
    assert _kept(plans, 'nativemin') == [(token, '1p7mm')]
    assert _kept(plans, '2mm') == [(token, '2mm')]
    assert _kept(plans, 'native') == [(token, '1p5mm')]
    path = f'/data/sub-01/ses-1/dwi/{_dwi_name("native")}'
    assert plans[path]['output_space_xfms'][0]['grid_zooms'] == (1.5, 1.5, 1.5)


def test_space_without_resolution_shares_a_grid_with_an_equal_voxel_size():
    """Two DWIs with the same voxel size make the same grid, so only one of them is used."""
    token = 'MNI152NLin2009cAsym'
    plans, decisions = assign_template_sources(
        [
            _dwi('nativemin', (2.0, 2.0, 2.0), [token]),
            _dwi('2mm', (2.0, 2.0, 2.0), [token]),
        ]
    )
    # "2mm" sorts before "nativemin"
    assert _kept(plans, '2mm') == [(token, '2mm')]
    assert _kept(plans, 'nativemin') == []
    assert [d['output'] for d in decisions] == ['space-MNI152NLin2009cAsym_res-2mm']


def test_same_grid_requested_twice_for_one_input():
    """A space without resolution and the same size requested explicitly are made once."""
    plans, decisions = assign_template_sources(
        [
            _dwi(
                '2mm',
                (2.0, 2.0, 2.0),
                [
                    'MNI152NLin2009cAsym',
                    'MNI152NLin2009cAsym:res-1',
                    'MNI152NLin2009cAsym:res-2mm',
                ],
            ),
        ]
    )
    assert _kept(plans, '2mm') == [
        ('MNI152NLin2009cAsym', '2mm'),
        ('MNI152NLin2009cAsym:res-1', '1'),
    ]
    assert _skipped(plans, '2mm') == []
    assert describe_template_decision(decisions[0]) == (
        f'space-MNI152NLin2009cAsym_res-2mm maps are made from {_dwi_name("2mm")} only. '
        'The output spaces MNI152NLin2009cAsym, MNI152NLin2009cAsym:res-2mm give that input '
        'the same grid, so the maps are made once, for MNI152NLin2009cAsym.'
    )


def test_different_acquisitions_do_not_compete():
    """Only DWIs that differ in nothing but res are compared."""
    token = 'MNI152NLin2009cAsym:res-2mm'
    plans, decisions = assign_template_sources(
        [
            _dwi('2mm', (2.0, 2.0, 2.0), [token], group='a'),
            _dwi('nativemin', (1.7, 1.7, 1.7), [token], group='b'),
        ]
    )
    assert decisions == []
    assert _kept(plans, '2mm') == [(token, '2mm')]
    assert _kept(plans, 'nativemin') == [(token, '2mm')]


def test_outputs_keep_the_requested_order():
    tokens = ['MNI152NLin2009cAsym:res-2mm', 'MNI152NLin2009cAsym:res-1', 'MNI152NLin2009cAsym']
    plans, _ = assign_template_sources([_dwi('2mm', (2.0, 2.0, 2.0), tokens)])
    assert [token for token, _ in _kept(plans, '2mm')] == tokens[:2]


def test_describe_template_output():
    assert describe_template_output('MNIInfant+2', '1p5mm') == (
        'space-MNIInfant_cohort-2_res-1p5mm'
    )
    assert describe_template_output('MNI152NLin6Asym', None) == 'space-MNI152NLin6Asym'


def test_plan_template_sources_reads_headers(tmp_path):
    """The subject workflow compares the voxel sizes in the DWI headers, grouped without res."""
    status = {'output_space_xfms': [_space('MNI152NLin2009cAsym:res-2mm')]}
    dwis_and_anats = []
    for res, zooms in (('2mm', (2.0, 2.0, 2.0)), ('nativemin', (1.7, 1.7, 1.7))):
        path = tmp_path / _dwi_name(res)
        img = nb.Nifti1Image(np.zeros((2, 2, 2, 2), dtype='float32'), np.eye(4))
        img.header.set_zooms((*zooms, 1.0))
        img.to_filename(path)
        entities = {
            'subject': '01',
            'session': '1',
            'acquisition': 'multi',
            'space': 'ACPC',
            'res': res,
            'desc': 'preproc',
            'suffix': 'dwi',
            'extension': '.nii.gz',
        }
        dwis_and_anats.append((SimpleNamespace(path=str(path), entities=entities), None))

    plans, decisions = _plan_template_sources(
        dwis_and_anats,
        {('no-anat', '1'): status},
    )
    assert [d['chosen'] for d in decisions] == [_dwi_name('nativemin')]
    assert plans[str(tmp_path / _dwi_name('2mm'))]['output_space_xfms'] == []


def test_subject_summary_lists_template_sources(tmp_path):
    """The HTML report's subject summary says which input made each template output."""
    text = 'space-MNI152NLin2009cAsym_res-2mm maps are made from a<b>.nii.gz only.'
    summary = SubjectSummary(
        subject_id='01',
        std_spaces=['MNI152NLin2009cAsym (res-2mm)'],
        nstd_spaces=[],
        template_sources=[text],
    )
    segment = summary._generate_segment()
    assert 'Template-space maps made from one of several inputs:' in segment
    assert '<li>space-MNI152NLin2009cAsym_res-2mm maps are made from a&lt;b&gt;.nii.gz' in segment

    # Nothing is added when no choice was made
    summary = SubjectSummary(subject_id='01', std_spaces=[], nstd_spaces=[])
    assert 'several inputs' not in summary._generate_segment()
