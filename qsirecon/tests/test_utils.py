"""Test utility functions."""

import json
import os
from types import SimpleNamespace

import pytest
from bids.layout import BIDSLayout, Query
from niworkflows.utils.testing import generate_bids_skeleton

import qsirecon.utils.bids as xbids
from qsirecon.data import load as load_data


def _layout_from_skeleton(tmp_path_factory, skeleton_name, test_name):
    """Generate a BIDS skeleton from a packaged YAML file and index it."""
    skeleton = load_data(f'tests/skeletons/{skeleton_name}')
    bids_dir = tmp_path_factory.mktemp(test_name) / 'bids'
    generate_bids_skeleton(str(bids_dir), str(skeleton))
    return BIDSLayout(
        bids_dir,
        validate=False,
        config=['bids', 'derivatives'],
    )


def test_collect_anatomical_data(tmp_path_factory):
    """Test collect_anatomical_data."""
    skeleton = load_data('tests/skeletons/longitudinal_anat.yml')
    bids_dir = tmp_path_factory.mktemp('test_collect_anatomical_data') / 'bids'
    generate_bids_skeleton(str(bids_dir), str(skeleton))

    layout = BIDSLayout(
        bids_dir,
        validate=False,
        config=['bids', 'derivatives'],
    )
    anat_input_filename = os.path.join(
        bids_dir,
        'sub-01',
        'anat',
        'sub-01_space-ACPC_desc-preproc_T1w.nii.gz',
    )
    anat_input_file = layout.get_file(anat_input_filename)

    if anat_input_file is None:
        _session_filter = None
    elif 'session' not in anat_input_file.entities:
        _session_filter = Query.NONE
    else:
        # Session-wise anatomical processing
        _session_filter = [anat_input_file.entities['session'], Query.NONE]

    anat_data, highres_anat_status = xbids.collect_anatomical_data(
        layout=layout,
        subject_id='01',
        session_id=_session_filter,
        needs_anat_transform=False,
        bids_filters={},
    )
    assert highres_anat_status['has_qsiprep_anat'] is True
    assert highres_anat_status['has_qsiprep_anat_transforms'] is True
    # These are collected
    assert anat_data['acpc_preproc'] is not None
    assert anat_data['acpc_brain_mask'] is not None
    assert anat_data['acpc_aseg'] is not None
    # The transforms to templates are resolved for the output spaces, not returned as files
    assert 'acpc_to_template_xfm' not in anat_data
    assert 'template_to_acpc_xfm' not in anat_data
    (space_xfms,) = highres_anat_status['output_space_xfms']
    assert space_xfms['space'] == 'MNI152NLin2009cAsym'
    assert len(space_xfms['acpc_to_template_xfm']) == 1
    # A number of inputs are not collected
    assert anat_data['acpc_aparc'] is None
    assert anat_data['acpc_csf_probseg'] is None
    assert anat_data['acpc_gm_probseg'] is None
    assert anat_data['acpc_wm_probseg'] is None
    assert highres_anat_status['has_qsiprep_probsegs'] is False
    # This should be collected, but is not because the file is in a session folder.
    assert anat_data['orig_to_acpc_xfm'] is None


def test_get_iterable_dwis_and_anats(tmp_path_factory):
    """Test get_iterable_dwis_and_anats."""
    skeleton = load_data('tests/skeletons/longitudinal_anat.yml')
    bids_dir = tmp_path_factory.mktemp('test_get_iterable_dwis_and_anats') / 'bids'
    generate_bids_skeleton(str(bids_dir), str(skeleton))

    layout = BIDSLayout(
        bids_dir,
        validate=False,
        config=['bids', 'derivatives'],
    )
    dwis_and_anats = xbids.get_iterable_dwis_and_anats(layout=layout)
    assert len(dwis_and_anats) == 1
    assert dwis_and_anats[0][0] is not None
    assert dwis_and_anats[0][1] is not None


# One subject with a preprocessed DWI in each of two sessions and a subject-level T1w.
# The ses-post DWI is in T1w space, so a filter can override the default space query.
TWO_SESSION_SKELETON = {
    '01': [
        {
            'anat': [
                {'space': 'ACPC', 'desc': 'preproc', 'suffix': 'T1w', 'extension': '.nii.gz'},
            ],
        },
        {
            'session': 'pre',
            'dwi': [
                {'space': 'ACPC', 'desc': 'preproc', 'suffix': 'dwi', 'extension': '.nii.gz'},
            ],
        },
        {
            'session': 'post',
            'dwi': [
                {'space': 'T1w', 'desc': 'preproc', 'suffix': 'dwi', 'extension': '.nii.gz'},
            ],
        },
    ],
}


@pytest.fixture(scope='module')
def two_session_bids_dir(tmp_path_factory):
    """Write the two-session skeleton to disk."""
    bids_dir = tmp_path_factory.mktemp('two_session') / 'bids'
    generate_bids_skeleton(str(bids_dir), TWO_SESSION_SKELETON)
    return bids_dir


@pytest.fixture(scope='module')
def two_session_layout(two_session_bids_dir):
    """Index the two-session skeleton."""
    return BIDSLayout(
        two_session_bids_dir,
        validate=False,
        config=['bids', 'derivatives'],
    )


@pytest.mark.parametrize(
    ('bids_filters', 'expected_sessions'),
    [
        (None, ['post', 'pre']),
        ({}, ['post', 'pre']),
        # Only the "dwi" filter applies to the DWI query.
        ({'acpc_preproc': {'suffix': 'T2w'}}, ['post', 'pre']),
        ({'dwi': {'session': 'pre'}}, ['pre']),
        ({'dwi': {'session': ['post']}}, ['post']),
        # A filter value replaces the default query value for the same entity.
        ({'dwi': {'space': 'T1w'}}, ['post']),
        ({'dwi': {'session': Query.NONE}}, []),
    ],
)
def test_get_iterable_dwis_and_anats_bids_filters(
    two_session_layout,
    bids_filters,
    expected_sessions,
):
    """The "dwi" entry of the BIDS filters limits which DWIs are reconstructed.

    Regression test for https://github.com/PennLINC/qsirecon/issues/119.
    """
    dwis_and_anats = xbids.get_iterable_dwis_and_anats(
        layout=two_session_layout,
        bids_filters=bids_filters,
    )
    sessions = sorted(dwi.entities['session'] for dwi, _ in dwis_and_anats)
    assert sessions == expected_sessions
    # Every selected DWI is still paired with the subject-level T1w.
    for _, anat in dwis_and_anats:
        assert anat is not None
        assert anat.entities['suffix'] == 'T1w'


def test_get_iterable_dwis_and_anats_does_not_modify_filters(two_session_layout):
    """The caller's filter dictionary is left unchanged."""
    bids_filters = {'dwi': {'session': 'pre'}}
    xbids.get_iterable_dwis_and_anats(layout=two_session_layout, bids_filters=bids_filters)
    assert bids_filters == {'dwi': {'session': 'pre'}}


@pytest.mark.parametrize(
    ('session_id', 'bids_filters', 'expected_sessions'),
    [
        (None, None, ['post', 'pre']),
        (['pre'], None, ['pre']),
        (['pre', 'post'], None, ['post', 'pre']),
        # Both selections apply.
        (['pre', 'post'], {'dwi': {'session': 'pre'}}, ['pre']),
        (['post'], {'dwi': {'session': 'pre'}}, []),
    ],
)
def test_get_iterable_dwis_and_anats_session_id(
    two_session_layout,
    session_id,
    bids_filters,
    expected_sessions,
):
    """``session_id`` limits the DWIs even when the layout indexes other sessions."""
    dwis_and_anats = xbids.get_iterable_dwis_and_anats(
        layout=two_session_layout,
        bids_filters=bids_filters,
        session_id=session_id,
    )
    sessions = sorted(dwi.entities['session'] for dwi, _ in dwis_and_anats)
    assert sessions == expected_sessions


def test_get_iterable_dwis_and_anats_session_id_keeps_sessionless(tmp_path_factory):
    """``session_id`` does not drop DWIs from datasets without sessions."""
    layout = _layout_from_skeleton(
        tmp_path_factory,
        'multimodal_anat.yml',
        'test_get_iterable_dwis_and_anats_sessionless',
    )
    expected = xbids.get_iterable_dwis_and_anats(layout=layout)
    assert len(expected) == 1
    assert 'session' not in expected[0][0].entities
    assert xbids.get_iterable_dwis_and_anats(layout=layout, session_id=['pre']) == expected


def test_get_iterable_dwis_and_anats_requires_desc_preproc(tmp_path):
    """Only ``desc-preproc`` DWIs are reconstructed, unless a filter asks for others."""
    bids_dir = tmp_path / 'bids'
    dwi = {'space': 'ACPC', 'suffix': 'dwi', 'extension': '.nii.gz'}
    skeleton = {'01': [{'dwi': [{**dwi, 'desc': 'preproc'}, {**dwi, 'desc': 'extra'}, dwi]}]}
    generate_bids_skeleton(str(bids_dir), skeleton)
    layout = BIDSLayout(bids_dir, validate=False, config=['bids', 'derivatives'])

    dwis_and_anats = xbids.get_iterable_dwis_and_anats(layout=layout)
    assert [dwi.entities.get('desc') for dwi, _ in dwis_and_anats] == ['preproc']

    dwis_and_anats = xbids.get_iterable_dwis_and_anats(
        layout=layout,
        bids_filters={'dwi': {'desc': 'extra'}},
    )
    assert [dwi.entities.get('desc') for dwi, _ in dwis_and_anats] == ['extra']


@pytest.fixture
def run_parse_args(tmp_path, monkeypatch):
    """Return a function that runs ``parse_args`` without leaking config between tests."""
    from qsirecon import config
    from qsirecon.cli.parser import parse_args

    # Setting every value to itself makes monkeypatch restore it after the test.
    for section in (config.execution, config.workflow, config.nipype, config.seeds):
        for name, value in list(vars(section).items()):
            if not name.startswith('__') and not isinstance(value, classmethod):
                monkeypatch.setattr(section, name, value)

    # Loading a config skips unset options, so clear what an earlier test may have set.
    for name in (
        '_layout',
        'layout',
        'bids_database_dir',
        'bids_filters',
        'participant_label',
        'session_id',
    ):
        monkeypatch.setattr(config.execution, name, None)

    monkeypatch.setattr(config.execution, 'processing_list', [])

    # parse_args only checks that the license file exists.
    license_file = tmp_path / 'license.txt'
    license_file.write_text('placeholder')

    def _run(bids_dir, *args, bids_filters=None):
        if bids_filters is not None:
            filter_file = tmp_path / 'filter.json'
            filter_file.write_text(json.dumps(bids_filters))
            args = (*args, '--bids-filter-file', str(filter_file))

        parse_args(
            [
                str(bids_dir),
                str(tmp_path / 'out'),
                'participant',
                '--recon-spec',
                'dipy_dki',
                '-w',
                str(tmp_path / 'work'),
                '--fs-license-file',
                str(license_file),
                '--notrack',
                *args,
            ]
        )
        return config

    return _run


def test_parse_args_applies_dwi_bids_filter(two_session_bids_dir, run_parse_args):
    """``--bids-filter-file`` limits the DWIs in the processing list.

    Regression test for https://github.com/PennLINC/qsirecon/issues/119.
    """
    config = run_parse_args(two_session_bids_dir, bids_filters={'dwi': {'session': 'pre'}})
    sessions = [dwi.entities['session'] for dwi, _ in config.execution.processing_list]
    assert sessions == ['pre']


def test_parse_args_session_id_with_database_dir(two_session_bids_dir, run_parse_args, tmp_path):
    """``--session-id`` is applied when the PyBIDS database indexes every session."""
    database_dir = tmp_path / 'bids_db'
    BIDSLayout(
        two_session_bids_dir,
        validate=False,
        config=['bids', 'derivatives'],
        database_path=database_dir,
    )
    config = run_parse_args(
        two_session_bids_dir,
        '--bids-database-dir',
        str(database_dir),
        '--session-id',
        'ses-pre',
    )
    assert sorted(config.execution.layout.get_sessions()) == ['post', 'pre']
    sessions = [dwi.entities['session'] for dwi, _ in config.execution.processing_list]
    assert sessions == ['pre']


@pytest.mark.parametrize(
    ('run_filter', 'expected_runs'),
    [
        (2, [2]),
        ('2', [2]),
        ([1, 2], [1, 2]),
        # null selects files without the entity.
        ([2, None], [None, 2]),
        ([1, '2'], [1, 2]),
        (None, [None]),
        ('*', [1, 2]),
    ],
)
def test_parse_args_integer_bids_filter(tmp_path, run_parse_args, run_filter, expected_runs):
    """Numbers in the filter file select runs, and survive the trip through the config file."""
    bids_dir = tmp_path / 'bids'
    dwi = {'space': 'ACPC', 'desc': 'preproc', 'suffix': 'dwi', 'extension': '.nii.gz'}
    skeleton = {'01': [{'dwi': [dwi, {'run': 1, **dwi}, {'run': 2, **dwi}]}]}
    generate_bids_skeleton(str(bids_dir), skeleton)

    config = run_parse_args(bids_dir, bids_filters={'dwi': {'run': run_filter}})

    def _get_runs(pairs):
        runs = [dwi.entities.get('run') for dwi, _ in pairs]
        return sorted(runs, key=lambda run: run or 0)

    assert _get_runs(config.execution.processing_list) == expected_runs

    # The workflow is built in another process, which reads the config from a file.
    filters = config.execution.bids_filters
    config_file = tmp_path / 'config.toml'
    config.to_filename(config_file)
    config.load(config_file)
    assert config.execution.bids_filters == filters
    assert _get_runs(config.execution.processing_list) == expected_runs


def test_parse_args_filter_value_containing_query(two_session_bids_dir, run_parse_args):
    """Only serialized PyBIDS queries are decoded, not any text containing "Query"."""
    config = run_parse_args(
        two_session_bids_dir,
        bids_filters={'dwi': {'acquisition': 'myQuery'}},
    )
    assert config.execution.bids_filters == {'dwi': {'acquisition': 'myQuery'}}


@pytest.mark.parametrize(
    ('args', 'bids_filters', 'expected_reports'),
    [
        ((), None, ['sub-01_ses-post.html', 'sub-01_ses-pre.html']),
        ((), {'dwi': {'session': 'pre'}}, ['sub-01_ses-pre.html']),
        (
            (),
            {'dwi': {'subject': '01', 'suffix': 'dwi', 'space': 'T1w'}},
            ['sub-01_ses-post.html'],
        ),
        (('--session-id', 'pre'), None, ['sub-01_ses-pre.html']),
    ],
)
def test_generate_reports_sessions(
    two_session_bids_dir,
    run_parse_args,
    monkeypatch,
    tmp_path,
    args,
    bids_filters,
    expected_reports,
):
    """One report is written per session that was processed, whatever the filters are."""
    from qsirecon.reports import core

    reports = []
    monkeypatch.setattr(
        core,
        'run_reports',
        lambda *args, out_filename, **kwargs: reports.append(out_filename),
    )
    run_parse_args(two_session_bids_dir, *args, bids_filters=bids_filters)
    errors = core.generate_reports(
        output_level='root',
        output_dir=tmp_path / 'out',
        run_uuid='test',
    )
    assert errors == []
    assert reports == expected_reports


def test_collect_anatomical_data_multimodal(tmp_path_factory):
    """A T1w and a coregistered T2w are both present. The T1w is used unless overridden."""
    layout = _layout_from_skeleton(
        tmp_path_factory,
        'multimodal_anat.yml',
        'test_collect_anatomical_data_multimodal',
    )

    anat_data, status = xbids.collect_anatomical_data(
        layout=layout,
        subject_id='01',
        session_id=Query.NONE,
        needs_anat_transform=True,
        bids_filters={},
    )
    assert status['has_qsiprep_anat'] is True
    assert status['has_qsiprep_anat_transforms'] is True
    assert anat_data['acpc_preproc'].endswith('sub-01_space-ACPC_desc-preproc_T1w.nii.gz')
    assert anat_data['acpc_brain_mask'].endswith('sub-01_space-ACPC_desc-brain_mask.nii.gz')

    # A BIDS filter keyed on the query name selects the T2w instead.
    anat_data, status = xbids.collect_anatomical_data(
        layout=layout,
        subject_id='01',
        session_id=Query.NONE,
        needs_anat_transform=True,
        bids_filters={'acpc_preproc': {'suffix': 'T2w'}},
    )
    assert status['has_qsiprep_anat'] is True
    assert anat_data['acpc_preproc'].endswith('sub-01_space-ACPC_desc-preproc_T2w.nii.gz')


def test_collect_anatomical_data_t2w_only(tmp_path_factory):
    """Only a T2w is present, as with ``--anat-modality T2w``."""
    layout = _layout_from_skeleton(
        tmp_path_factory,
        't2w_anat.yml',
        'test_collect_anatomical_data_t2w_only',
    )

    anat_data, status = xbids.collect_anatomical_data(
        layout=layout,
        subject_id='01',
        session_id=Query.NONE,
        needs_anat_transform=True,
        bids_filters={},
    )
    assert status['has_qsiprep_anat'] is True
    assert status['has_qsiprep_anat_transforms'] is True
    assert anat_data['acpc_preproc'].endswith('sub-01_space-ACPC_desc-preproc_T2w.nii.gz')


def test_collect_anatomical_data_duplicate_error(tmp_path_factory):
    """Two files of the same modality raise an error that names the query and the files."""
    layout = _layout_from_skeleton(
        tmp_path_factory,
        'multimodal_anat.yml',
        'test_collect_anatomical_data_duplicate_error',
    )

    with pytest.raises(ValueError, match='More than one file matched the "acpc_preproc"') as exc:
        xbids.collect_anatomical_data(
            layout=layout,
            subject_id='01',
            session_id=Query.NONE,
            needs_anat_transform=False,
            bids_filters={'acpc_preproc': {'suffix': 'T2w', 'desc': ['preproc', 'unfatsat']}},
        )

    message = str(exc.value)
    assert "'suffix': 'T2w'" in message
    assert 'sub-01_space-ACPC_desc-preproc_T2w.nii.gz' in message
    assert 'sub-01_space-ACPC_desc-unfatsat_T2w.nii.gz' in message


def test_collect_anatomical_data_missing_transform_error(tmp_path_factory):
    """A required but missing transform raises an error that names the query."""
    layout = _layout_from_skeleton(
        tmp_path_factory,
        't2w_anat.yml',
        'test_collect_anatomical_data_missing_transform_error',
    )
    # Leave the dataset without any template transforms. (A dataset that has transforms
    # for another template is covered in test_utils_spaces.py and test_utils_transforms.py.)
    for xfm in layout.get(suffix='xfm', extension='.h5', return_type='file'):
        os.remove(xfm)

    layout = BIDSLayout(layout.root, validate=False, config=['bids', 'derivatives'])

    with pytest.raises(ValueError, match='no "acpc_to_template_xfm" file was found') as exc:
        xbids.collect_anatomical_data(
            layout=layout,
            subject_id='01',
            session_id=Query.NONE,
            needs_anat_transform=True,
            bids_filters={},
        )

    message = str(exc.value)
    assert "'suffix': 'xfm'" in message
    assert '(none)' in message

    # Without the requirement, the missing transform only clears the status flag.
    _, status = xbids.collect_anatomical_data(
        layout=layout,
        subject_id='01',
        session_id=Query.NONE,
        needs_anat_transform=False,
        bids_filters={},
    )
    assert status['has_qsiprep_anat'] is True
    assert status['has_qsiprep_anat_transforms'] is False
    assert status['output_space_xfms'] == []


def test_collect_anatomical_data_native_frame_anat(tmp_path_factory):
    """AC-PC anatomicals are used when QSIPrep also wrote them in the anatomical frame.

    With ``anat`` or ``dwiref`` among QSIPrep's output spaces, the preprocessed T1w,
    brain mask and dseg are also written with no ``space`` entity, which the queries
    would otherwise match next to the ``space-ACPC`` files.
    """
    layout = _layout_from_skeleton(
        tmp_path_factory,
        'native_frame_anat.yml',
        'test_collect_anatomical_data_native_frame_anat',
    )

    anat_data, status = xbids.collect_anatomical_data(
        layout=layout,
        subject_id='01',
        session_id=Query.NONE,
        needs_anat_transform=True,
        bids_filters={},
    )
    assert status['has_qsiprep_anat'] is True
    assert status['has_qsiprep_anat_transforms'] is True
    assert anat_data['acpc_preproc'].endswith('sub-01_space-ACPC_desc-preproc_T1w.nii.gz')
    assert anat_data['acpc_brain_mask'].endswith('sub-01_space-ACPC_desc-brain_mask.nii.gz')
    assert anat_data['acpc_seg'].endswith('sub-01_space-ACPC_dseg.nii.gz')
    assert anat_data['acpc_aseg'].endswith('sub-01_space-ACPC_desc-aseg_dseg.nii.gz')


def test_collect_anatomical_data_no_space_anat(tmp_path_factory):
    """Anatomicals with no ``space`` entity are still used when there is no AC-PC copy."""
    skeleton = {
        '01': [
            {
                'anat': [
                    {'desc': 'preproc', 'suffix': 'T1w', 'extension': '.nii.gz'},
                    {'desc': 'brain', 'suffix': 'mask', 'extension': '.nii.gz'},
                    {'suffix': 'dseg', 'extension': '.nii.gz'},
                ],
            },
        ],
    }
    bids_dir = tmp_path_factory.mktemp('test_collect_anatomical_data_no_space_anat') / 'bids'
    generate_bids_skeleton(str(bids_dir), skeleton)
    layout = BIDSLayout(bids_dir, validate=False, config=['bids', 'derivatives'])

    anat_data, status = xbids.collect_anatomical_data(
        layout=layout,
        subject_id='01',
        session_id=Query.NONE,
        needs_anat_transform=False,
        bids_filters={},
    )
    assert status['has_qsiprep_anat'] is True
    assert anat_data['acpc_preproc'].endswith('sub-01_desc-preproc_T1w.nii.gz')
    assert anat_data['acpc_brain_mask'].endswith('sub-01_desc-brain_mask.nii.gz')
    assert anat_data['acpc_seg'].endswith('sub-01_dseg.nii.gz')


def test_get_iterable_dwis_and_anats_native_frame_anat(tmp_path_factory):
    """The ACPC DWI is paired with the AC-PC T1w, not the anatomical-frame one.

    The ``space-anat`` DWI is not selected, because only ``T1w`` and ``ACPC`` DWIs are.
    """
    layout = _layout_from_skeleton(
        tmp_path_factory,
        'native_frame_anat.yml',
        'test_get_iterable_dwis_and_anats_native_frame_anat',
    )
    dwis_and_anats = xbids.get_iterable_dwis_and_anats(layout=layout)
    assert len(dwis_and_anats) == 1
    dwi, anat = dwis_and_anats[0]
    assert dwi.entities['space'] == 'ACPC'
    assert anat.entities['space'] == 'ACPC'


def test_prefer_acpc_space():
    """Test _prefer_acpc_space."""
    acpc = SimpleNamespace(entities={'space': 'ACPC'})
    no_space = SimpleNamespace(entities={})

    assert xbids._prefer_acpc_space([no_space, acpc]) == [acpc]
    assert xbids._prefer_acpc_space([no_space]) == [no_space]
    assert xbids._prefer_acpc_space([]) == []


def test_collect_anatomical_data_no_session():
    """A session filter of None means no anatomical image was paired with the DWI."""
    anat_data, status = xbids.collect_anatomical_data(
        layout=None,
        subject_id='01',
        session_id=None,
        needs_anat_transform=False,
    )
    assert anat_data == {}
    assert status == {
        'output_space_xfms': [],
        'odf_rois_to_acpc_xfm': None,
        'template_xfm_edges': [],
        'has_qsiprep_anat': False,
        'has_qsiprep_anat_transforms': False,
        'has_qsiprep_probsegs': False,
    }


@pytest.mark.parametrize(
    ('labels', 'has_probsegs'),
    [
        (('CSF', 'GM', 'WM'), True),
        (('GM', 'WM'), False),
        ((), False),
    ],
)
def test_collect_anatomical_data_probsegs(tmp_path, labels, has_probsegs):
    """Tissue probability maps are optional, and only usable when all three are present."""
    anat = [
        {'space': 'ACPC', 'desc': 'preproc', 'suffix': 'T1w', 'extension': '.nii.gz'},
        {'space': 'ACPC', 'desc': 'brain', 'suffix': 'mask', 'extension': '.nii.gz'},
    ]
    anat += [
        {'space': 'ACPC', 'label': label, 'suffix': 'probseg', 'extension': '.nii.gz'}
        for label in labels
    ]
    bids_dir = tmp_path / 'bids'
    generate_bids_skeleton(str(bids_dir), {'01': [{'anat': anat}]})
    layout = BIDSLayout(bids_dir, validate=False, config=['bids', 'derivatives'])

    anat_data, status = xbids.collect_anatomical_data(
        layout=layout,
        subject_id='01',
        session_id=Query.NONE,
        needs_anat_transform=False,
    )
    assert status['has_qsiprep_anat'] is True
    assert status['has_qsiprep_probsegs'] is has_probsegs
    for label in ('CSF', 'GM', 'WM'):
        assert (anat_data[f'acpc_{label.lower()}_probseg'] is not None) is (label in labels)


def test_get_iterable_dwis_and_anats_modalities(tmp_path_factory):
    """The DWI is paired with the T1w when both modalities exist, and the T2w otherwise."""
    layout = _layout_from_skeleton(
        tmp_path_factory,
        'multimodal_anat.yml',
        'test_get_iterable_dwis_and_anats_multimodal',
    )
    dwis_and_anats = xbids.get_iterable_dwis_and_anats(layout=layout)
    assert len(dwis_and_anats) == 1
    assert dwis_and_anats[0][1].entities['suffix'] == 'T1w'

    layout = _layout_from_skeleton(
        tmp_path_factory,
        't2w_anat.yml',
        'test_get_iterable_dwis_and_anats_t2w_only',
    )
    dwis_and_anats = xbids.get_iterable_dwis_and_anats(layout=layout)
    assert len(dwis_and_anats) == 1
    assert dwis_and_anats[0][1].entities['suffix'] == 'T2w'


def test_get_iterable_dwis_and_anats_multiple_subjects(tmp_path_factory):
    """Each DWI is paired with an anatomical image from its own subject, or with none.

    Regression test for https://github.com/PennLINC/qsirecon/issues/440.
    """

    # generate_bids_skeleton modifies the file entries, so each one must be a new dictionary.
    def _image(suffix):
        return {'space': 'ACPC', 'desc': 'preproc', 'suffix': suffix, 'extension': '.nii.gz'}

    def _subject_level():
        return [{'anat': [_image('T1w')]}, {'session': 'A', 'dwi': [_image('dwi')]}]

    def _session_level():
        return [{'session': 'A', 'anat': [_image('T1w')], 'dwi': [_image('dwi')]}]

    skeleton = {
        '01': _subject_level(),
        '02': _session_level(),
        '03': _session_level(),
        '04': _subject_level(),
        # No anatomical image at either level
        '05': [{'session': 'A', 'dwi': [_image('dwi')]}],
    }
    bids_dir = tmp_path_factory.mktemp('test_get_iterable_dwis_and_anats_subjects') / 'bids'
    generate_bids_skeleton(str(bids_dir), skeleton)
    layout = BIDSLayout(bids_dir, validate=False, config=['bids', 'derivatives'])

    dwis_and_anats = xbids.get_iterable_dwis_and_anats(layout=layout)
    assert len(dwis_and_anats) == 5
    anat_names = {
        dwi_scan.entities['subject']: anat_scan and anat_scan.filename
        for dwi_scan, anat_scan in dwis_and_anats
    }
    assert anat_names == {
        '01': 'sub-01_space-ACPC_desc-preproc_T1w.nii.gz',
        '02': 'sub-02_ses-A_space-ACPC_desc-preproc_T1w.nii.gz',
        '03': 'sub-03_ses-A_space-ACPC_desc-preproc_T1w.nii.gz',
        '04': 'sub-04_space-ACPC_desc-preproc_T1w.nii.gz',
        '05': None,
    }


def test_select_preferred_anat():
    """Test _select_preferred_anat."""
    t1w = SimpleNamespace(entities={'suffix': 'T1w'})
    t2w = SimpleNamespace(entities={'suffix': 'T2w'})
    flair = SimpleNamespace(entities={'suffix': 'FLAIR'})

    # T1w wins over T2w regardless of order
    assert xbids._select_preferred_anat([t2w, t1w]) == [t1w]
    # Only the preferred modality is dropped; duplicates within it are kept
    assert xbids._select_preferred_anat([t1w, t2w, t1w]) == [t1w, t1w]
    # T2w is used when there is no T1w
    assert xbids._select_preferred_anat([t2w, flair]) == [t2w]
    # Unknown modalities pass through untouched
    assert xbids._select_preferred_anat([flair]) == [flair]
    assert xbids._select_preferred_anat([]) == []


def test_find_fs_path(tmp_path_factory):
    """Test find_fs_path."""
    from qsirecon.interfaces.freesurfer import find_fs_path

    fs_subjects_dir = tmp_path_factory.mktemp('freesurfer_01')
    (fs_subjects_dir / 'sub-01').mkdir(parents=True)

    # If you pass in None, you get None
    assert find_fs_path(freesurfer_dir=None, subject_id='01', session_id=None) is None

    # If you pass in a valid path with subject ID that doesn't exist, you get None
    assert find_fs_path(freesurfer_dir=fs_subjects_dir, subject_id='fail', session_id=None) is None

    # If you pass in a valid path with subject ID that exists, you get the path
    fs_path = find_fs_path(freesurfer_dir=fs_subjects_dir, subject_id='01', session_id=None)
    assert fs_path.name == 'sub-01'

    # If you pass in a valid path with subject ID that exists and session ID, you get the path
    (fs_subjects_dir / 'sub-01_ses-01').mkdir(parents=True)
    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id='01',
    )
    assert fs_path.name == 'sub-01_ses-01'

    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id='02',
    )
    assert fs_path.name == 'sub-01'

    # If you pass in a valid path with subject ID that exists and session ID, you get the path
    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id=['01', Query.NONE],
    )
    assert fs_path.name == 'sub-01_ses-01'

    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id=['02', Query.NONE],
    )
    assert fs_path.name == 'sub-01'

    (fs_subjects_dir / 'sub-01_ses-01.long.sub-01').mkdir(parents=True)
    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id='01',
    )
    assert fs_path.name == 'sub-01_ses-01.long.sub-01'

    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id=['01', Query.NONE],
    )
    assert fs_path.name == 'sub-01_ses-01.long.sub-01'

    # Now without sub- and ses- prefixes.
    fs_subjects_dir = tmp_path_factory.mktemp('freesurfer_02')
    (fs_subjects_dir / '01').mkdir(parents=True)

    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id=None,
    )
    assert fs_path.name == '01'

    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id='01',
    )
    assert fs_path.name == '01'

    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id=['01', Query.NONE],
    )
    assert fs_path.name == '01'

    (fs_subjects_dir / '01_01').mkdir(parents=True)
    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id='01',
    )
    assert fs_path.name == '01_01'

    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id=['01', Query.NONE],
    )
    assert fs_path.name == '01_01'

    (fs_subjects_dir / '01_01.long.01').mkdir(parents=True)
    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id='01',
    )
    assert fs_path.name == '01_01.long.01'

    fs_path = find_fs_path(
        freesurfer_dir=fs_subjects_dir,
        subject_id='01',
        session_id=['01', Query.NONE],
    )
    assert fs_path.name == '01_01.long.01'


def test_deep_update_dict_basic():
    """Test basic dictionary update with deep_update_dict."""
    from qsirecon.utils.misc import deep_update_dict

    base = {'a': 1, 'b': 2}
    update = {'b': 3, 'c': 4}
    result = deep_update_dict(base, update)
    assert result == {'a': 1, 'b': 3, 'c': 4}
    # Verify it modifies in place
    assert base == {'a': 1, 'b': 3, 'c': 4}


def test_deep_update_dict_nested():
    """Test nested dictionary merging."""
    from qsirecon.utils.misc import deep_update_dict

    base = {
        'Model': {'param1': 'a', 'param2': 'b'},
        'Other': {'x': 1},
    }
    update = {
        'Model': {'param2': 'c', 'param3': 'd'},
        'Other': {'y': 2},
    }
    result = deep_update_dict(base, update)
    assert result == {
        'Model': {'param1': 'a', 'param2': 'c', 'param3': 'd'},
        'Other': {'x': 1, 'y': 2},
    }


def test_deep_update_dict_deeply_nested():
    """Test deeply nested dictionary merging."""
    from qsirecon.utils.misc import deep_update_dict

    base = {
        'level1': {
            'level2': {
                'level3': {'a': 1, 'b': 2},
                'other': 'value',
            }
        }
    }
    update = {
        'level1': {
            'level2': {
                'level3': {'b': 3, 'c': 4},
            }
        }
    }
    result = deep_update_dict(base, update)
    assert result == {
        'level1': {
            'level2': {
                'level3': {'a': 1, 'b': 3, 'c': 4},
                'other': 'value',
            }
        }
    }


def test_deep_update_dict_replace_non_dict():
    """Test that non-dict values are replaced."""
    from qsirecon.utils.misc import deep_update_dict

    # Replace dict with non-dict
    base = {'key': {'nested': 'value'}}
    update = {'key': 'simple_value'}
    result = deep_update_dict(base, update)
    assert result == {'key': 'simple_value'}

    # Replace non-dict with dict
    base = {'key': 'simple_value'}
    update = {'key': {'nested': 'value'}}
    result = deep_update_dict(base, update)
    assert result == {'key': {'nested': 'value'}}


def test_deep_update_dict_empty():
    """Test with empty dictionaries."""
    from qsirecon.utils.misc import deep_update_dict

    # Empty update
    base = {'a': 1, 'b': {'c': 2}}
    update = {}
    result = deep_update_dict(base, update)
    assert result == {'a': 1, 'b': {'c': 2}}

    # Empty base
    base = {}
    update = {'a': 1, 'b': {'c': 2}}
    result = deep_update_dict(base, update)
    assert result == {'a': 1, 'b': {'c': 2}}


def test_deep_update_dict_mixed_types():
    """Test with mixed types (lists, numbers, strings)."""
    from qsirecon.utils.misc import deep_update_dict

    base = {
        'dict_key': {'nested': 'value'},
        'list_key': [1, 2, 3],
        'string_key': 'hello',
        'number_key': 42,
    }
    update = {
        'dict_key': {'nested': 'updated', 'new': 'value'},
        'list_key': [4, 5],  # Lists are replaced, not merged
        'string_key': 'world',
        'number_key': 100,
    }
    result = deep_update_dict(base, update)
    assert result == {
        'dict_key': {'nested': 'updated', 'new': 'value'},
        'list_key': [4, 5],
        'string_key': 'world',
        'number_key': 100,
    }


def test_conditional_doc():
    """Test ConditionalDoc."""
    from nipype.interfaces.base import Undefined

    from qsirecon.utils.boilerplate import ConditionalDoc

    # Test with a value but no formatting
    doc = ConditionalDoc(if_true='A passing test.', if_false='A failing test.')
    assert doc.get_doc(value=True) == 'A passing test.'
    assert doc.get_doc(value=False) == 'A failing test.'
    # Undefined inherits from if_false when not specified.
    assert doc.get_doc(value=Undefined) == 'A failing test.'
    # Integers are fine.
    assert doc.get_doc(value=1) == 'A passing test.'
    # Only actual booleans are treated as such. 0 is not False.
    assert doc.get_doc(value=0) == 'A passing test.'
    assert doc.get_doc(value='test') == 'A passing test.'
    assert doc.get_doc(value='') == 'A passing test.'

    # Test with a value and formatting
    doc = ConditionalDoc(
        if_true='A passing test with value {value}.',
        if_false='A failing test with value {value}.',
        if_undefined='An undefined test with value {value}.',
    )
    assert doc.get_doc(value=True) == 'A passing test with value True.'
    assert doc.get_doc(value=False) == 'A failing test with value False.'
    assert doc.get_doc(value=Undefined) == 'An undefined test with value <undefined>.'
    # Integers are fine.
    assert doc.get_doc(value=1) == 'A passing test with value 1.'
    assert doc.get_doc(value=0) == 'A passing test with value 0.'
    # Floats are fine.
    assert doc.get_doc(value=0.5) == 'A passing test with value 0.5.'
    assert doc.get_doc(value=-0.5) == 'A passing test with value -0.5.'

    assert doc.get_doc(value='test') == 'A passing test with value test.'
    assert doc.get_doc(value='') == 'A passing test with value .'


def test_build_documentation():
    """Test build_documentation."""
    import nipype.pipeline.engine as pe

    from qsirecon.interfaces.tortoise import EstimateTensor
    from qsirecon.utils.boilerplate import build_documentation

    # Test with an interface object
    interface = EstimateTensor(reg_mode='DIAG', free_water_diffusivity=3000, write_cs=False)
    doc = build_documentation(interface)
    assert doc == (
        'All b-values were used for tensor fitting. '
        'Free water diffusivity was set to 3000 (mu m)^2/s. '
        'Tensor fitting was performed with DIAG regularization.'
    )

    # Test with a node
    node = pe.Node(
        EstimateTensor(reg_mode='DIAG', free_water_diffusivity=3000, write_cs=False),
        name='estimate_tensor',
    )
    doc = build_documentation(node)
    assert doc == (
        'All b-values were used for tensor fitting. '
        'Free water diffusivity was set to 3000 (mu m)^2/s. '
        'Tensor fitting was performed with DIAG regularization.'
    )


def test_response_function_conversion(tmp_path_factory):
    """Test response function conversion."""
    import json

    import numpy as np

    from qsirecon.utils.misc import (
        bids_response_function_to_mrtrix,
        mrtrix_response_function_to_bids,
    )

    response_function = np.random.random((6, 5))
    txt_file = tmp_path_factory.mktemp('test_response_function_conversion') / 'test.txt'
    with open(txt_file, 'w') as f:
        np.savetxt(f, response_function)

    arr = mrtrix_response_function_to_bids(txt_file)
    assert np.allclose(arr, response_function)

    json_file = tmp_path_factory.mktemp('test_response_function_conversion') / 'test.json'
    with open(json_file, 'w') as f:
        json.dump({'ResponseFunction': {'Coefficients': arr}}, f)

    arr2 = bids_response_function_to_mrtrix(json_file)
    assert np.allclose(arr2, response_function)
