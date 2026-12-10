# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copied recent function write_bidsignore
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#

import json
import os
import sys
import warnings
from pathlib import Path

import filelock
from bids import BIDSLayout
from bids.utils import listify
from nipype.interfaces.base import isdefined
from nipype.interfaces.utility.base import _ravel
from nipype.pipeline import engine as pe
from packaging.version import Version

from .. import config
from .spaces import dedupe_specs, resolve_auto_cohort
from .transforms import (
    ANAT_SPACE,
    NoTransformChainError,
    Xfm,
    chain_files,
    fetch_templateflow_xfm,
    find_transform_chain,
    templateflow_edges,
)

LOGGER = config.loggers.utils

#: Names the input dataset may give the anatomical space in from-/to- labels
ANAT_ALIASES = ('ACPC', 'T1w', 'T2w')
#: The template that the ROIs for the ODF reports are drawn in
#: (data/tpl-MNI152NLin2009cAsym_atlas-crossingfibers_res-01_dseg.nii.gz)
ODF_ROI_SPACE = 'MNI152NLin2009cAsym'
#: The ``io_spec.yaml`` queries for the transforms between the anatomical space and a
#: template, with the entity that names the template in each.
#: Their results become edges of a transform graph instead of workflow inputs.
TEMPLATE_XFM_QUERIES = {'acpc_to_template_xfm': 'to', 'template_to_acpc_xfm': 'from'}
#: Whether a chain of transforms to an output space needs a file in each direction for
#: every step. Scalar maps are only ever resampled from the anatomical space into a
#: template, so one direction is enough.
OUTPUT_SPACE_CHAINS_BIDIRECTIONAL = False


class BIDSError(ValueError):
    def __init__(self, message, bids_root):
        indent = 10
        header = '{sep} BIDS root folder: "{bids_root}" {sep}'.format(
            bids_root=bids_root, sep=''.join(['-'] * indent)
        )
        self.msg = '\n{header}\n{indent}{message}\n{footer}'.format(
            header=header,
            indent=''.join([' '] * (indent + 1)),
            message=message,
            footer=''.join(['-'] * len(header)),
        )
        super().__init__(self.msg)
        self.bids_root = bids_root


class BIDSWarning(RuntimeWarning):
    pass


def collect_participants(bids_dir, participant_label=None, strict=False, bids_validate=True):
    """
    List the participants under the BIDS root and checks that participants
    designated with the participant_label argument exist in that folder.

    Returns the list of participants to be finally processed.

    Requesting all subjects in a BIDS directory root:

    >>> collect_participants('ds114')
    ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10']

    Requesting two subjects, given their IDs:

    >>> collect_participants('ds114', participant_label=['02', '04'])
    ['02', '04']

    Requesting two subjects, given their IDs (works with 'sub-' prefixes):

    >>> collect_participants('ds114', participant_label=['sub-02', 'sub-04'])
    ['02', '04']

    Requesting two subjects, but one does not exist:

    >>> collect_participants('ds114', participant_label=['02', '14'])
    ['02']

    >>> collect_participants('ds114', participant_label=['02', '14'],
    ...                      strict=True)  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    qsirecon.utils.bids.BIDSError:
    ...


    """
    if isinstance(bids_dir, BIDSLayout):
        layout = bids_dir
    else:
        raise Exception('A layout is required')

    all_participants = set(layout.get_subjects())

    # Error: bids_dir does not contain subjects
    if not all_participants:
        raise BIDSError(
            'Could not find participants. Please make sure the BIDS data '
            'structure is present and correct. Datasets can be validated '
            'online using the BIDS Validator '
            '(http://incf.github.io/bids-validator/).\n'
            'If you are using Docker for Mac or Docker for Windows, you '
            'may need to adjust your "File sharing" preferences.',
            bids_dir,
        )

    # No --participant-label was set, return all
    if not participant_label:
        return sorted(all_participants)

    if isinstance(participant_label, str):
        participant_label = [participant_label]

    # Drop sub- prefixes
    participant_label = [sub.removeprefix('sub-') for sub in participant_label]
    # Remove duplicates
    participant_label = sorted(set(participant_label))
    # Remove labels not found
    found_label = sorted(set(participant_label) & set(all_participants))
    if not found_label:
        raise BIDSError(
            'Could not find participants [{}]'.format(', '.join(participant_label)), bids_dir
        )

    # Warn if some IDs were not found
    notfound_label = sorted(set(participant_label) - set(all_participants))
    if notfound_label:
        exc = BIDSError(
            'Some participants were not found: {}'.format(', '.join(notfound_label)), bids_dir
        )
        if strict:
            raise exc
        warnings.warn(exc.msg, BIDSWarning)

    return found_label


# Order of preference when a preprocessed dataset contains more than one anatomical
# modality. QSIPrep derives the brain mask, tissue segmentations, and template transforms
# from its primary anatomical image (the T1w unless ``--anat-modality T2w`` was used) and
# only coregisters the other modality to it, so the T1w is the safer spatial reference.
ANAT_MODALITY_PREFERENCE = ('T1w', 'T2w')
#: The ``space`` entity of QSIPrep's AC-PC-aligned anatomical derivatives.
ACPC_SPACE = 'ACPC'


def _select_preferred_anat(files):
    """Keep only the files of the most-preferred anatomical modality that is present.

    Parameters
    ----------
    files : :obj:`list` of :obj:`bids.layout.BIDSFile`
        Candidate anatomical images, possibly mixing T1w and T2w suffixes.

    Returns
    -------
    :obj:`list` of :obj:`bids.layout.BIDSFile`
        The subset of ``files`` whose suffix is the first entry of
        :data:`ANAT_MODALITY_PREFERENCE` found among them.
        If no file has a preferred suffix, ``files`` is returned unchanged.
    """
    for modality in ANAT_MODALITY_PREFERENCE:
        matching = [f for f in files if f.entities.get('suffix') == modality]
        if matching:
            return matching
    return files


def _prefer_acpc_space(files):
    """Keep only the AC-PC-space files when some candidates have no ``space`` entity.

    QSIPrep writes its anatomical derivatives in AC-PC space (``space-ACPC``).
    When ``anat`` or ``dwiref`` is among its ``--output-spaces``, it also writes the
    preprocessed anatomical image, brain mask and ``dseg`` in the anatomical frame before
    AC-PC alignment, with no ``space`` entity, as fMRIPrep names its native-space outputs.
    Those images are not aligned with the ``space-ACPC`` DWI.
    Older QSIPrep derivatives gave the AC-PC images no ``space`` entity, so files
    without one are kept when no ``space-ACPC`` file is present.

    Parameters
    ----------
    files : :obj:`list` of :obj:`bids.layout.BIDSFile`
        Candidate files, possibly mixing ``space-ACPC`` files and files with no ``space``.

    Returns
    -------
    :obj:`list` of :obj:`bids.layout.BIDSFile`
        The ``space-ACPC`` files in ``files``, or ``files`` unchanged if there are none.
    """
    acpc_files = [f for f in files if f.entities.get('space') == ACPC_SPACE]
    return acpc_files or files


def _describe_query(name, query, files, subject_id, session_id):
    """Format a BIDS query and its results for a log message or error.

    Parameters
    ----------
    name : :obj:`str`
        Key of the query in ``io_spec.yaml`` (e.g., ``'acpc_preproc'``).
    query : :obj:`dict`
        Entity filters that were passed to :meth:`bids.layout.BIDSLayout.get`.
    files : :obj:`list` of :obj:`str`
        Paths that the query matched. May be empty.
    subject_id : :obj:`str`
        Subject label used in the query.
    session_id
        Session filter used in the query (see :func:`collect_anatomical_data`).

    Returns
    -------
    :obj:`str`
        A multi-line description of the query and the matched files.
    """
    full_query = {'subject': subject_id, 'session': session_id, **query}
    if files:
        files_str = '\n\t'.join(files)
    else:
        files_str = '(none)'

    return f'Query "{name}": {full_query}\nFiles found:\n\t{files_str}'


def collect_anatomical_data(
    *,
    layout,
    subject_id,
    session_id,
    needs_anat_transform,
    output_spaces=None,
    bids_filters=None,
):
    """Collect the preprocessed anatomical files that reconstruction workflows can use.

    Each entry of the ``anat`` section of ``io_spec.yaml`` is a BIDS query for one kind
    of anatomical derivative written by QSIPrep (or an ingressed pipeline): the
    AC-PC-aligned anatomical image, its brain mask, tissue segmentations, and the
    transforms between AC-PC and template space.
    Every query is run for the requested subject and session.
    The image queries must match at most one file.
    The two transform queries (:data:`TEMPLATE_XFM_QUERIES`) match one file per template
    the data were normalized to, and are indexed as a graph of transforms rather than
    returned as files.

    The image queries accept files in AC-PC space or with no ``space`` entity, as older
    QSIPrep derivatives named them.
    When both match, as when QSIPrep also wrote its anatomicals in the unaligned
    anatomical frame for an ``anat`` or ``dwiref`` output space, the ``space-ACPC`` files
    are kept (see :func:`_prefer_acpc_space`).

    The ``acpc_preproc`` query accepts either a T1w or a T2w image.
    When QSIPrep was run with a T1w and a T2w it writes both to the ``anat`` folder,
    so a query may match one of each.
    In that case the modality listed first in :data:`ANAT_MODALITY_PREFERENCE` is kept.
    Use ``bids_filters`` (keyed by query name) to override this, for example
    ``{'acpc_preproc': {'suffix': 'T2w'}}``.

    Parameters
    ----------
    layout : :obj:`bids.layout.BIDSLayout`
        Layout of the preprocessed input dataset.
    subject_id : :obj:`str`
        Subject label, without the ``sub-`` prefix.
    session_id : None or :obj:`bids.layout.Query` or :obj:`list`
        Session filter passed to :meth:`bids.layout.BIDSLayout.get`.
        ``None`` means no anatomical image was paired with the DWI, so nothing is
        collected and every status flag is ``False``.
        ``Query.NONE`` selects subject-level files (no ``ses-`` entity).
        A list such as ``['01', Query.NONE]`` selects files from session ``01`` or
        from the subject level.
    needs_anat_transform : :obj:`bool`
        Whether the reconstruction workflow requires transforms between AC-PC and
        template space (for example because atlases were requested).
        If ``True`` and no transforms are found, a :class:`ValueError` is raised.
    output_spaces : :obj:`list` of :obj:`~qsirecon.utils.spaces.SpaceSpec`, optional
        The template spaces to find transforms for.
        Defaults to the spaces requested with ``--output-spaces``.
    bids_filters : :obj:`dict`, optional
        Overrides for the ``io_spec.yaml`` queries, keyed by query name.
        Each value is a dictionary of entity filters that is merged into that query.
        A filter on a transform query limits which of the dataset's transforms are used.

    Returns
    -------
    anat_data : :obj:`dict`
        One entry per image query name, holding the matched path or ``None``.
        Keys are ``acpc_preproc``, ``acpc_brain_mask``, ``acpc_seg``, ``acpc_aseg``,
        ``acpc_aparc``, ``acpc_csf_probseg``, ``acpc_gm_probseg``, ``acpc_wm_probseg``,
        and ``orig_to_acpc_xfm``.
    status : :obj:`dict`
        Flags describing what was found:

        - ``has_qsiprep_anat``: both ``acpc_preproc`` and ``acpc_brain_mask`` were found.
        - ``has_qsiprep_anat_transforms``: the input dataset has anatomical-to-template
          transforms, and every requested output space is reached with them.
        - ``output_space_xfms``: one entry per requested output space and resolution,
          as returned by :func:`resolve_output_space_transforms`.
          Empty when the dataset has no anatomical-to-template transforms.
        - ``has_qsiprep_probsegs``: the CSF, GM, and WM probability maps were all found.
          They are optional, because recent versions of QSIPrep do not write them.
        - ``odf_rois_to_acpc_xfm``: the list of transforms, in the order ANTs takes
          them, that bring the ODF report ROIs from the template they are drawn in to
          the anatomical space, or ``None`` when they could not be found, in which case
          the ODF figures are not made.
        - ``template_xfm_edges``: the template transforms in the input dataset, as
          :class:`~qsirecon.utils.transforms.Xfm` edges, for choosing atlases with.
          It is not a workflow setting, so remove it before passing the status on.

    Raises
    ------
    ValueError
        If an image query matches more than one file of the same modality,
        if a requested output space cannot be reached from the transforms in the
        input dataset, or if ``needs_anat_transform`` is ``True`` and the transforms
        are missing.
        The message includes the query and the files it matched.
    """
    import yaml

    from qsirecon.data import load as load_data

    anat_data = {}
    status = {
        'output_space_xfms': [],
        'odf_rois_to_acpc_xfm': None,
        'template_xfm_edges': [],
    }

    if session_id is None:
        LOGGER.warning('Assuming no anatomical data.')
        status['has_qsiprep_anat'] = False
        status['has_qsiprep_anat_transforms'] = False
        status['has_qsiprep_probsegs'] = False
        return anat_data, status

    _spec = yaml.safe_load(load_data.readable('io_spec.yaml').read_text())
    queries = _spec['queries']['anat']

    if output_spaces is None:
        output_spaces = config.workflow.output_space_specs()

    # Every template the data were normalized to is collected, because several output
    # spaces may be requested and a cohort is part of the from-/to- label (MNIInfant+2)
    # and may not be known in advance.
    for name, entity in TEMPLATE_XFM_QUERIES.items():
        queries[name].pop(entity, None)

    # Apply filters. These may override anything.
    bids_filters = bids_filters or {}
    for acq in queries.keys():
        if acq in bids_filters:
            queries[acq].update(bids_filters[acq])

    descriptions = {}
    # Every template transform in the input dataset, as edges of a transform graph
    dataset_edges = []
    for name, query in queries.items():
        found = layout.get(
            subject=subject_id,
            session=session_id,
            **query,
        )
        # Describe the raw result so that errors and warnings list everything that matched,
        # including candidates dropped by the modality preference below.
        descriptions[name] = _describe_query(
            name,
            query,
            [f.path for f in found],
            subject_id,
            session_id,
        )

        acpc_found = _prefer_acpc_space(found)
        if len(acpc_found) < len(found):
            ignored = [f.path for f in found if f not in acpc_found]
            LOGGER.info(
                f'Both AC-PC-space and unaligned files matched the "{name}" query. '
                'Using the space-ACPC file(s) and ignoring:\n\t' + '\n\t'.join(ignored)
            )
            found = acpc_found

        if name == 'acpc_preproc' and len(found) > 1:
            preferred = _select_preferred_anat(found)
            ignored = [f.path for f in found if f not in preferred]
            if ignored:
                modality = preferred[0].entities.get('suffix')
                LOGGER.info(
                    f'More than one anatomical modality matched the "{name}" query. '
                    f'Using the {modality} image(s) and ignoring:\n\t' + '\n\t'.join(ignored)
                )
            found = preferred

        files = [f.path for f in found]
        entity = TEMPLATE_XFM_QUERIES.get(name)
        if entity:
            for f in files:
                template = get_entity(f, entity) or ''
                if not template or template in ANAT_ALIASES:
                    continue

                if entity == 'to':
                    dataset_edges.append(Xfm(path=f, frm=ANAT_SPACE, to=template))
                else:
                    dataset_edges.append(Xfm(path=f, frm=template, to=ANAT_SPACE))

            continue

        if len(files) == 1:
            anat_data[name] = files[0]
        elif len(files) > 1:
            raise ValueError(
                f'More than one file matched the "{name}" query. '
                'Use --bids-filter-file to narrow the query down to a single file.\n'
                f'{descriptions[name]}'
            )
        else:
            anat_data[name] = None

    # Identify the found anatomical files.
    LOGGER.info(
        (
            f'Collected anatomical data:\n'
            f'{yaml.dump(anat_data, default_flow_style=False, indent=4)}'
        ),
    )

    status['has_qsiprep_anat'] = True
    for name in ('acpc_preproc', 'acpc_brain_mask'):
        if not anat_data[name]:
            LOGGER.warning(
                f'No preprocessed anatomical "{name}" file found. '
                'Anatomical data from the preprocessed dataset will not be used.\n'
                f'{descriptions[name]}'
            )
            status['has_qsiprep_anat'] = False

    # Recent versions of QSIPrep do not write tissue probability maps, so they are optional.
    status['has_qsiprep_probsegs'] = all(
        anat_data[name] for name in ('acpc_csf_probseg', 'acpc_gm_probseg', 'acpc_wm_probseg')
    )

    has_direction = {
        'acpc_to_template_xfm': any(xfm.frm == ANAT_SPACE for xfm in dataset_edges),
        'template_to_acpc_xfm': any(xfm.to == ANAT_SPACE for xfm in dataset_edges),
    }
    for name, found in has_direction.items():
        if found:
            continue

        if needs_anat_transform:
            raise ValueError(
                'The reconstruction workflow requires transforms between AC-PC and '
                f'template space, but no "{name}" file was found.\n'
                f'{descriptions[name]}'
            )

        LOGGER.warning(f'No "{name}" transform found.\n{descriptions[name]}')

    # Scalar maps only go from the anatomical space to a template, so the output spaces
    # need the dataset to have transforms in that direction and no other.
    status['has_qsiprep_anat_transforms'] = has_direction['acpc_to_template_xfm']
    if not status['has_qsiprep_anat_transforms']:
        LOGGER.warning(
            'The input dataset has no anatomical-to-template transforms. '
            'Template-space outputs and the ROIs for the ODF reports will not be available.'
        )
    else:
        try:
            status['output_space_xfms'] = resolve_output_space_transforms(
                dataset_edges,
                output_spaces,
            )
        except ValueError as exc:
            raise ValueError(f'{exc} (sub-{subject_id})') from None

        if not config.execution.skip_odf_reports:
            status['odf_rois_to_acpc_xfm'] = _odf_roi_transforms(dataset_edges)

    status['template_xfm_edges'] = dataset_edges
    return anat_data, status


def _odf_roi_transforms(dataset_edges):
    """Find the transforms that bring the ODF report ROIs into the anatomical space.

    The ROIs are drawn in MNI152NLin2009cAsym, whatever the output spaces are. The input
    dataset's own transform from that template is used when there is one. Otherwise
    the ROIs are chained through TemplateFlow's template-to-template transforms to a
    template the dataset does have.

    Parameters
    ----------
    dataset_edges : :obj:`list` of :class:`~qsirecon.utils.transforms.Xfm`
        The template transforms in the input dataset.

    Returns
    -------
    files : :obj:`list` of :obj:`str` or None
        The transforms in the order ANTs takes them.
        None if no chain was found or a transform could not be downloaded,
        in which case the ODF figures are not made.
    """
    try:
        try:
            edges = dataset_edges
            path = find_transform_chain(edges, ODF_ROI_SPACE, ANAT_SPACE, bidirectional=False)
        except NoTransformChainError:
            edges = [*dataset_edges, *templateflow_edges()]
            path = find_transform_chain(edges, ODF_ROI_SPACE, ANAT_SPACE, bidirectional=False)

        return [
            fetch_templateflow_xfm(xfm) if xfm.source == 'templateflow' else xfm.path
            for xfm in chain_files(edges, path)
        ]
    except Exception as exc:
        # The ROIs only feed a report figure, so nothing here should stop the build
        LOGGER.warning(
            f'Could not find transforms from {ODF_ROI_SPACE}, the space of the ROIs used in '
            f'the ODF reports, to the anatomical space ({exc}). The ODF figures will not be '
            'included in the reports.'
        )
        return None


def resolve_output_space_transforms(dataset_edges, output_spaces):
    """Find the anatomical-to-template transforms for every requested output space.

    ``cohort-auto`` is first replaced with the cohort the input dataset was normalized
    to, and the specs are then de-duplicated, so that two spellings of one space give
    one set of outputs. Spaces that differ only in resolution share their transforms.

    The input dataset's own transform to a template is used when there is one.
    Otherwise the dataset's transforms are chained with the template-to-template
    transforms TemplateFlow distributes (see :func:`_chain_to_template`).

    Parameters
    ----------
    dataset_edges : :obj:`list` of :class:`~qsirecon.utils.transforms.Xfm`
        The template transforms in the input dataset.
    output_spaces : :obj:`list` of :obj:`~qsirecon.utils.spaces.SpaceSpec`
        The requested output spaces.

    Returns
    -------
    resolved : :obj:`list` of :obj:`dict`
        One entry per output space and resolution, in the order requested, with:

        - ``token``: the spec as an ``--output-spaces`` token, with its cohort named.
          :meth:`~qsirecon.utils.spaces.SpaceSpec.from_token` turns it back into a spec.
        - ``space``: the template, with any cohort appended as ``+<cohort>``.
        - ``acpc_to_template_xfm``: the transforms that resample an image from the
          anatomical space into the template, in the order ANTs takes them.
        - ``transform_path``: the list of spaces a chain goes through, from the
          anatomical space to the template, or ``None`` when the dataset's own
          transform is used.

        Every value is a string, a list of strings or ``None``, so the entries can be
        written to JSON.

    Raises
    ------
    ValueError
        If a requested space cannot be reached. No output space is skipped: asking
        for a space that cannot be written is treated as a mistake in the request.
    """
    normalized_to = sorted({xfm.to for xfm in dataset_edges if xfm.frm == ANAT_SPACE})
    specs = dedupe_specs(resolve_auto_cohort(spec, normalized_to) for spec in output_spaces)

    chains = {}
    resolved = []
    for spec in specs:
        target = spec.fullname
        if target not in chains:
            try:
                chains[target] = _chain_to_template(dataset_edges, target)
            except NoTransformChainError as exc:
                available = ', '.join(_space_token(name) for name in normalized_to)
                raise ValueError(
                    f'The output space {spec} was requested, but the input dataset has no '
                    f'transform to it. It has transforms to: {available}. {exc} '
                    'Request one of those with --output-spaces, or rerun QSIPrep with '
                    f'{spec.space} among its --output-spaces.'
                ) from None

            if chains[target]['transform_path']:
                LOGGER.warning(
                    f'The input dataset has no transform to the output space {target}. '
                    f'Chaining transforms through '
                    f'{" -> ".join(chains[target]["transform_path"])}, '
                    'with template-to-template transforms from TemplateFlow.'
                )

        resolved.append({'token': str(spec), 'space': target, **chains[target]})

    return resolved


def _chain_to_template(dataset_edges, target):
    """Find the transforms that resample an image from the anatomical space into a template.

    The input dataset's own transform is used when there is one. Otherwise the
    anatomical-to-template transforms in the input dataset are chained with the
    template-to-template transforms TemplateFlow distributes, which are downloaded
    if they are on the chain.

    Parameters
    ----------
    dataset_edges : :obj:`list` of :class:`~qsirecon.utils.transforms.Xfm`
        The template transforms in the input dataset.
    target : :obj:`str`
        The template, with any cohort appended as ``+<cohort>``.

    Returns
    -------
    chain : :obj:`dict`
        ``acpc_to_template_xfm`` is the list of transform files in the order ANTs takes
        them.
        ``transform_path`` is the list of spaces the chain goes through, or ``None``
        when the dataset's own transform is used.

    Raises
    ------
    NoTransformChainError
        If the template cannot be reached, with the reason as its message.
    ValueError
        If the dataset has more than one transform for a step of the chain.
    """
    bidirectional = OUTPUT_SPACE_CHAINS_BIDIRECTIONAL
    try:
        edges = dataset_edges
        path = find_transform_chain(edges, ANAT_SPACE, target, bidirectional=bidirectional)
    except NoTransformChainError:
        edges = [*dataset_edges, *templateflow_edges()]
        try:
            path = find_transform_chain(edges, ANAT_SPACE, target, bidirectional=bidirectional)
        except NoTransformChainError:
            raise NoTransformChainError(
                f'TemplateFlow has no transforms that link them to {target}.'
            ) from None

    try:
        steps = chain_files(edges, path)
    except ValueError as exc:
        raise ValueError(
            f'{exc}\nUse --bids-filter-file to narrow the "acpc_to_template_xfm" query down '
            'to a single file per template.'
        ) from None

    files = [
        fetch_templateflow_xfm(xfm) if xfm.source == 'templateflow' else xfm.path for xfm in steps
    ]
    return {
        'acpc_to_template_xfm': files,
        'transform_path': path if len(path) > 2 else None,
    }


def _space_token(name):
    """Spell a ``from-``/``to-`` label such as ``MNIInfant+2`` as an --output-spaces token."""
    template, _, cohort = name.partition('+')
    return f'{template}:cohort-{cohort}' if cohort else template


def write_derivative_description(
    bids_dir,
    deriv_dir,
    dataset_links=None,
):
    """Write dataset_description.json file for derivatives.

    Parameters
    ----------
    bids_dir : :obj:`str`
        Path to the BIDS derivative dataset being processed.
    deriv_dir : :obj:`str`
        Path to the output QSIRecon dataset.
    dataset_links : :obj:`dict`, optional
        Dictionary of dataset links to include in the dataset description.
    """
    from qsirecon import __version__

    # Keys deriving from source dataset
    orig_dset_description = os.path.join(bids_dir, 'dataset_description.json')
    if os.path.isfile(orig_dset_description):
        with open(orig_dset_description) as fobj:
            desc = json.load(fobj)
    else:
        LOGGER.warning(f'Dataset description DNE: {orig_dset_description}')
        desc = {}

    # Check if the dataset type is derivative
    if 'DatasetType' not in desc.keys():
        LOGGER.warning(f"DatasetType key not in {orig_dset_description}. Assuming 'derivative'.")
        desc['DatasetType'] = 'derivative'

    if desc.get('DatasetType', 'derivative') != 'derivative':
        raise ValueError(
            f"DatasetType key in {orig_dset_description} is not 'derivative'. "
            'QSIRecon only works on derivative datasets.'
        )

    # Update dataset description
    desc['Name'] = 'QSIRecon output'
    DOWNLOAD_URL = f'https://github.com/PennLINC/qsirecon/archive/{__version__}.tar.gz'
    generated_by = desc.get('GeneratedBy', [])
    generated_by.insert(
        0,
        {
            'Name': 'qsirecon',
            'Version': __version__,
            'CodeURL': DOWNLOAD_URL,
        },
    )
    desc['GeneratedBy'] = generated_by
    desc['HowToAcknowledge'] = 'Include the generated boilerplate in the methods section.'

    # Keys that can only be set by environment
    if 'QSIRECON_DOCKER_TAG' in os.environ:
        desc['GeneratedBy'][0]['Container'] = {
            'Type': 'docker',
            'Tag': f'pennlinc/qsirecon:{os.environ["QSIRECON_DOCKER_TAG"]}',
        }
    elif 'QSIRECON_SINGULARITY_URL' in os.environ:
        desc['GeneratedBy'][0]['Container'] = {
            'Type': 'singularity',
            'URI': os.getenv('QSIRECON_SINGULARITY_URL'),
        }

    if 'DatasetDOI' in desc:
        desc['SourceDatasetsURLs'] = [f'https://doi.org/{desc["DatasetDOI"]}']

    dataset_links = dataset_links.copy()

    # Replace local templateflow path with URL
    dataset_links['templateflow'] = 'https://github.com/templateflow/templateflow'

    # Don't inherit DatasetLinks from preprocessing derivatives
    desc['DatasetLinks'] = {k: str(v) for k, v in dataset_links.items()}

    out_dset_description = os.path.join(deriv_dir, 'dataset_description.json')
    lock_file = os.path.join(deriv_dir, 'qsirecon_dataset_description.lock')
    with filelock.SoftFileLock(lock_file, timeout=60):
        if os.path.isfile(out_dset_description):
            with open(out_dset_description) as fo:
                old_dset_desc = json.load(fo)

            old_version = old_dset_desc['GeneratedBy'][0]['Version']
            if Version(__version__).public != Version(old_version).public:
                LOGGER.warning(f'Previous output generated by version {old_version} found.')
        else:
            with open(out_dset_description, 'w') as fo:
                json.dump(desc, fo, indent=4, sort_keys=True)


def write_atlas_dataset_description(atlas_dir):
    """Write dataset_description.json file for Atlas derivatives.

    Parameters
    ----------
    atlas_dir : :obj:`str`
        Path to the output QSIRecon Atlases dataset.
    """
    import json
    import os

    from qsirecon import __version__

    DOWNLOAD_URL = f'https://github.com/PennLINC/qsirecon/archive/{__version__}.tar.gz'

    desc = {
        'Name': 'QSIRecon Atlases',
        'DatasetType': 'atlas',
        'GeneratedBy': [
            {
                'Name': 'qsirecon',
                'Version': __version__,
                'CodeURL': DOWNLOAD_URL,
            },
        ],
        'HowToAcknowledge': 'Include the generated boilerplate in the methods section.',
    }
    os.makedirs(atlas_dir, exist_ok=True)

    atlas_dset_description = os.path.join(atlas_dir, 'dataset_description.json')
    if os.path.isfile(atlas_dset_description):
        with open(atlas_dset_description) as fo:
            old_desc = json.load(fo)

        old_version = old_desc['GeneratedBy'][0]['Version']
        if Version(__version__).public != Version(old_version).public:
            LOGGER.warning(f'Previous output generated by version {old_version} found.')

    else:
        with open(atlas_dset_description, 'w') as fo:
            json.dump(desc, fo, indent=4, sort_keys=True)


def write_bidsignore(deriv_dir):
    bids_ignore = (
        '*.html',
        'logs/',
        'figures/',  # Reports
        '*_xfm.*',  # Unspecified transform files
        '*.surf.gii',  # Unspecified structural outputs
        # Unspecified functional outputs
        '*_boldref.nii.gz',
        '*_bold.func.gii',
        '*_mixing.tsv',
        '*_timeseries.tsv',
    )
    ignore_file = Path(deriv_dir) / '.bidsignore'

    lock_file = os.path.join(deriv_dir, 'qsirecon_bidsignore.lock')
    with filelock.SoftFileLock(lock_file, timeout=60):
        ignore_file.write_text('\n'.join(bids_ignore) + '\n')


def validate_input_dir(exec_env, bids_dir, participant_label):
    # Ignore issues and warnings that should not influence qsirecon
    import subprocess
    import tempfile

    validator_config_dict = {
        'ignore': [
            'EVENTS_COLUMN_ONSET',
            'EVENTS_COLUMN_DURATION',
            'TSV_EQUAL_ROWS',
            'TSV_EMPTY_CELL',
            'TSV_IMPROPER_NA',
            'VOLUME_COUNT_MISMATCH',
            'INCONSISTENT_SUBJECTS',
            'INCONSISTENT_PARAMETERS',
            'PARTICIPANT_ID_COLUMN',
            'PARTICIPANT_ID_MISMATCH',
            'TASK_NAME_MUST_DEFINE',
            'PHENOTYPE_SUBJECTS_MISSING',
            'STIMULUS_FILE_MISSING',
            'EVENTS_TSV_MISSING',
            'TSV_IMPROPER_NA',
            'ACQTIME_FMT',
            'Participants age 89 or higher',
            'DATASET_DESCRIPTION_JSON_MISSING',
            'FILENAME_COLUMN',
            'WRONG_NEW_LINE',
            'MISSING_TSV_COLUMN_CHANNELS',
            'MISSING_TSV_COLUMN_IEEG_CHANNELS',
            'MISSING_TSV_COLUMN_IEEG_ELECTRODES',
            'UNUSED_STIMULUS',
            'CHANNELS_COLUMN_SFREQ',
            'CHANNELS_COLUMN_LOWCUT',
            'CHANNELS_COLUMN_HIGHCUT',
            'CHANNELS_COLUMN_NOTCH',
            'CUSTOM_COLUMN_WITHOUT_DESCRIPTION',
            'ACQTIME_FMT',
            'SUSPICIOUSLY_LONG_EVENT_DESIGN',
            'SUSPICIOUSLY_SHORT_EVENT_DESIGN',
            'MISSING_TSV_COLUMN_EEG_ELECTRODES',
            'MISSING_SESSION',
            'NO_T1W',
        ],
        'ignoredFiles': ['/README', '/dataset_description.json', '/participants.tsv'],
    }
    # Limit validation only to data from requested participants
    if participant_label:
        all_subs = {s.name[4:] for s in bids_dir.glob('sub-*')}
        selected_subs = {s.removeprefix('sub-') for s in participant_label}
        bad_labels = selected_subs.difference(all_subs)
        if bad_labels:
            error_msg = (
                'Data for requested participant(s) label(s) not found. Could '
                'not find data for participant(s): %s. Please verify the requested '
                'participant labels.'
            )
            if exec_env == 'docker':
                error_msg += (
                    ' This error can be caused by the input data not being '
                    'accessible inside the docker container. Please make sure all '
                    'volumes are mounted properly (see https://docs.docker.com/'
                    'engine/reference/commandline/run/#mount-volume--v---read-only)'
                )
            if exec_env == 'singularity':
                error_msg += (
                    ' This error can be caused by the input data not being '
                    'accessible inside the singularity container. Please make sure '
                    'all paths are mapped properly (see https://www.sylabs.io/'
                    'guides/3.0/user-guide/bind_paths_and_mounts.html)'
                )
            raise RuntimeError(error_msg % ','.join(bad_labels))

        ignored_subs = all_subs.difference(selected_subs)
        if ignored_subs:
            for sub in ignored_subs:
                validator_config_dict['ignoredFiles'].append(f'/sub-{sub}/**')
    with tempfile.NamedTemporaryFile('w+') as temp:
        temp.write(json.dumps(validator_config_dict))
        temp.flush()
        try:
            subprocess.check_call(['bids-validator', bids_dir, '-c', temp.name])
        except FileNotFoundError:
            print('bids-validator does not appear to be installed', file=sys.stderr)


def _get_shub_version(singularity_url):
    raise ValueError('Not yet implemented')


def clean_datasinks(workflow: pe.Workflow, qsirecon_suffix: str | None) -> pe.Workflow:
    """Overwrite the base_directory of Datasinks."""
    out_dir = Path(config.execution.output_dir)
    if qsirecon_suffix:
        out_dir = out_dir / 'derivatives' / f'qsirecon-{qsirecon_suffix}'

    for node in workflow.list_node_names():
        node_name = node.split('.')[-1]
        if node_name.startswith(('ds_', '_ds_')):
            workflow.get_node(node).inputs.base_directory = str(out_dir)

    return workflow


def get_entity(filename, entity):
    """Extract a given entity from a BIDS filename via string manipulation.

    Parameters
    ----------
    filename : :obj:`str`
        Path to the BIDS file.
    entity : :obj:`str`
        The entity to extract from the filename.

    Returns
    -------
    entity_value : :obj:`str` or None
        The BOLD file's entity value associated with the requested entity.
    """
    import os
    import re

    folder, file_base = os.path.split(filename)

    # Allow + sign, which is not allowed in BIDS,
    # but is used by templateflow for the MNIInfant template.
    entity_values = re.findall(f'{entity}-([a-zA-Z0-9+]+)', file_base)
    entity_value = None if len(entity_values) < 1 else entity_values[0]
    if entity == 'space' and entity_value is None:
        foldername = os.path.basename(folder)
        if foldername == 'anat':
            entity_value = 'T1w'
        elif foldername == 'func':
            entity_value = 'native'
        else:
            raise ValueError(f'Unknown space for {filename}')

    return entity_value


def get_iterable_dwis_and_anats(layout, bids_filters=None, session_id=None):
    """Pair each preprocessed DWI with the anatomical image it should use.

    DWIs are found by querying for ``desc-preproc`` ``dwi`` images in ``T1w`` or ``ACPC``
    space in any session.
    The ``dwi`` entry of ``bids_filters`` is added to that query, and its values replace
    the defaults for the same entities.
    For each DWI, the anatomical candidates are the ``T1w`` and ``T2w`` images in AC-PC
    space (or without a ``space`` entity) from the DWI's own subject, in the DWI's own
    session or, if that session has none, at the subject level.
    The ``space-ACPC`` images are preferred over ones without a ``space`` entity.
    When both a T1w and a T2w are available, the modality listed first in
    :data:`ANAT_MODALITY_PREFERENCE` is chosen.

    The anatomical image returned here determines which session's anatomical derivatives
    are collected (see :func:`collect_anatomical_data`) and which DWIs share one
    anatomical workflow.
    The image itself is collected again by :func:`collect_anatomical_data`.

    Parameters
    ----------
    layout : :obj:`bids.layout.BIDSLayout`
        Layout of the preprocessed input dataset.
    bids_filters : :obj:`dict` or None, optional
        BIDS filters from ``--bids-filter-file``, keyed by query name.
        Only the ``dwi`` entry is used here.
        For example, ``{"dwi": {"session": "pre"}}`` selects the DWIs from session
        ``pre`` only.
    session_id : :obj:`list` of :obj:`str` or None, optional
        Session labels from ``--session-id``, without the ``ses-`` prefix.
        DWIs from other sessions are dropped, after ``bids_filters`` is applied.
        DWIs without a session are kept, as they are when the other sessions are left out
        of the index (see :meth:`qsirecon.config.execution.init`).

    Returns
    -------
    dwis_and_anats : :obj:`list` of :obj:`tuple`
        One two-element tuple per DWI.
        The first element is the DWI :obj:`bids.layout.BIDSFile` and the second is the
        anatomical :obj:`bids.layout.BIDSFile`, or ``None`` if no anatomical image was
        found for that DWI.
    """
    from bids.layout import Query

    dwi_query = {
        'suffix': 'dwi',
        'session': Query.OPTIONAL,
        'space': ['T1w', 'ACPC'],
        'desc': 'preproc',
        'extension': ['nii', 'nii.gz'],
    }
    dwi_query.update((bids_filters or {}).get('dwi', {}))

    dwis_and_anats = []
    dwi_files = layout.get(**dwi_query)
    if session_id:
        # An existing PyBIDS database may index sessions that were not requested.
        dwi_files = [f for f in dwi_files if f.entities.get('session') in (None, *session_id)]

    for dwi_scan in dwi_files:
        subject = dwi_scan.entities['subject']
        subject_level_anats = layout.get(
            subject=subject,
            suffix=['T1w', 'T2w'],
            session=Query.NONE,
            space=[Query.NONE, 'ACPC'],
            extension=['nii', 'nii.gz'],
        )

        session_level_anats = []
        if dwi_session := dwi_scan.entities.get('session'):
            session_level_anats = layout.get(
                subject=subject,
                suffix=['T1w', 'T2w'],
                session=dwi_session,
                space=[Query.NONE, 'ACPC'],
                extension=['nii', 'nii.gz'],
            )

        if not (session_level_anats or subject_level_anats):
            anat_scan = None
        else:
            best_anat_source = session_level_anats or subject_level_anats
            anat_scan = _select_preferred_anat(_prefer_acpc_space(best_anat_source))[0]

        dwis_and_anats.append((dwi_scan, anat_scan))
    return dwis_and_anats


def _find_nearest_path(path_dict, input_path):
    """Find the nearest relative path from an input path to a dictionary of paths.

    If ``input_path`` is not relative to any of the paths in ``path_dict``,
    the absolute path string is returned.
    If ``input_path`` is already a BIDS-URI, then it will be returned unmodified.

    Parameters
    ----------
    path_dict : dict of (str, Path)
        A dictionary of paths.
    input_path : Path
        The input path to match.

    Returns
    -------
    matching_path : str
        The nearest relative path from the input path to a path in the dictionary.
        This is either the concatenation of the associated key from ``path_dict``
        and the relative path from the associated value from ``path_dict`` to ``input_path``,
        or the absolute path to ``input_path`` if no matching path is found from ``path_dict``.

    Examples
    --------
    >>> from pathlib import Path
    >>> path_dict = {
    ...     'bids::': Path('/data/derivatives/fmriprep'),
    ...     'bids:raw:': Path('/data'),
    ...     'bids:deriv-0:': Path('/data/derivatives/source-1'),
    ... }
    >>> input_path = Path('/data/derivatives/source-1/sub-01/func/sub-01_task-rest_bold.nii.gz')
    >>> _find_nearest_path(path_dict, input_path)  # match to 'bids:deriv-0:'
    'bids:deriv-0:sub-01/func/sub-01_task-rest_bold.nii.gz'
    >>> input_path = Path('/out/sub-01/func/sub-01_task-rest_bold.nii.gz')
    >>> _find_nearest_path(path_dict, input_path)  # no match- absolute path
    '/out/sub-01/func/sub-01_task-rest_bold.nii.gz'
    >>> input_path = Path('/data/sub-01/func/sub-01_task-rest_bold.nii.gz')
    >>> _find_nearest_path(path_dict, input_path)  # match to 'bids:raw:'
    'bids:raw:sub-01/func/sub-01_task-rest_bold.nii.gz'
    >>> input_path = 'bids::sub-01/func/sub-01_task-rest_bold.nii.gz'
    >>> _find_nearest_path(path_dict, input_path)  # already a BIDS-URI
    'bids::sub-01/func/sub-01_task-rest_bold.nii.gz'
    """
    # Don't modify BIDS-URIs
    if isinstance(input_path, str) and input_path.startswith('bids:'):
        return input_path

    input_path = Path(input_path)
    matching_path = None
    for key, path in path_dict.items():
        if input_path.is_relative_to(path):
            relative_path = input_path.relative_to(path)
            if (matching_path is None) or (len(relative_path.parts) < len(matching_path.parts)):
                matching_key = key
                matching_path = relative_path

    if matching_path is None:
        matching_path = str(input_path.absolute())
    else:
        matching_path = f'{matching_key}{matching_path}'

    return matching_path


def _get_bidsuris(in_files, dataset_links, out_dir):
    """Convert input paths to BIDS-URIs using a dictionary of dataset links."""
    in_files = listify(in_files)
    in_files = _ravel(in_files)
    # Remove undefined inputs
    in_files = [f for f in in_files if isdefined(f)]
    # Convert the dataset links to BIDS URI prefixes
    updated_keys = {f'bids:{k}:': Path(v) for k, v in dataset_links.items()}
    updated_keys['bids::'] = Path(out_dir)
    # Convert the paths to BIDS URIs
    out = [_find_nearest_path(updated_keys, f) for f in in_files]
    return out
