# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:


import json
import os
import sys
from copy import deepcopy
from glob import glob

import nipype.pipeline.engine as pe
import yaml
from bids.layout import Query
from dipy import __version__ as dipy_ver
from nilearn import __version__ as nilearn_ver
from nipype import __version__ as nipype_ver
from nipype.interfaces import utility as niu
from nipype.utils.filemanip import split_filename
from niworkflows.engine.workflows import LiterateWorkflow as Workflow
from niworkflows.utils.misc import fix_multi_T1w_source_name
from packaging.version import Version

from .. import config
from ..data import load as load_data
from ..interfaces.bids import CopyAtlas


def init_qsirecon_wf():
    """Organize the execution of qsirecon, with a sub-workflow for each subject."""
    ver = Version(config.environment.version)
    qsirecon_wf = Workflow(name=f'qsirecon_{ver.major}_{ver.minor}_wf')
    qsirecon_wf.base_dir = config.execution.work_dir

    if config.workflow.input_type not in ('qsiprep', 'hcpya', 'ukb'):
        raise NotImplementedError(
            f'{config.workflow.input_type} is not supported as recon-input yet.'
        )

    to_recon_list = config.execution.participant_label

    for subject_id in to_recon_list:
        single_subject_wf = init_single_subject_recon_wf(subject_id=subject_id)

        single_subject_wf.config['execution']['crashdump_dir'] = str(
            config.execution.output_dir / f'sub-{subject_id}' / 'log' / config.execution.run_uuid
        )
        for node in single_subject_wf._get_all_nodes():
            node.config = deepcopy(single_subject_wf.config)
        qsirecon_wf.add_nodes([single_subject_wf])

        # Dump a copy of the config file into the log directory
        log_dir = (
            config.execution.output_dir / f'sub-{subject_id}' / 'log' / config.execution.run_uuid
        )
        log_dir.mkdir(exist_ok=True, parents=True)
        config.to_filename(log_dir / 'qsirecon.toml')

        # Dump a copy of the recon spec into the log directory as well
        recon_spec = _load_recon_spec(config.workflow.recon_spec)
        with open(log_dir / 'recon_spec.yaml', 'w') as f:
            yaml.dump(recon_spec, f, default_flow_style=False, sort_keys=False, indent=4)

    return qsirecon_wf


def init_single_subject_recon_wf(subject_id):
    """Organize the reconstruction pipeline for a single subject.

    Reconstruction is performed using a separate workflow for each dwi series.

    Parameters
    ----------
    subject_id : str
        Single subject label
    """
    from ..interfaces.bids import DerivativesDataSink
    from ..interfaces.gradients import _classify_shell_scheme
    from ..interfaces.ingress import QSIPrepDWIIngress
    from ..interfaces.interchange import (
        ReconWorkflowInputs,
        anatomical_workflow_outputs,
        qsiprep_output_names,
        recon_workflow_anatomical_input_fields,
        recon_workflow_input_fields,
    )
    from ..interfaces.reports import AboutSummary, SubjectSummary
    from ..utils.atlases import collect_atlases
    from ..utils.bids import collect_anatomical_data
    from ..utils.spaces import describe_template_decision
    from .recon.anatomical import (
        init_dwi_recon_anatomical_workflow,
        init_highres_recon_anatomical_wf,
    )
    from .recon.build_workflow import init_dwi_recon_workflow

    spec = _load_recon_spec(config.workflow.recon_spec)
    workflow = Workflow(name=f'sub-{subject_id}_{spec["name"]}')

    spec_desc = ' ' + spec.get('description', '')
    workflow.__desc__ = f"""
Reconstruction was
performed using *QSIRecon* {config.__version__} (@cieslak2021qsiprep),
according to the "{spec.get('name', 'UNKNOWN')}" pipeline.{spec_desc}

"""
    workflow.__postdesc__ = f"""

Many internal operations of *QSIRecon* use
*Nipype* {nipype_ver} (@nipype1; @nipype2; RRID:SCR_002502),
*Nilearn* {nilearn_ver} [@nilearn, RRID:SCR_001362], and
*Dipy* {dipy_ver} [@dipy].
For more details on the pipeline, see [the section corresponding
to workflows in *QSIRecon*'s documentation]\
(https://qsirecon.readthedocs.io/en/latest/builtin_workflows.html).


### References

    """
    dwis_and_anats = [
        pair
        for pair in config.execution.processing_list
        if pair[0].entities['subject'] == subject_id
    ]

    if len(dwis_and_anats) == 0:
        config.loggers.workflow.info('No dwi files found for %s', subject_id)
        return workflow

    anat_ingress_nodes = {}
    anat_input_files = [pair[1] for pair in dwis_and_anats]

    highres_anat_wfs = {}
    highres_anat_statuses = {}
    # Atlas configs carry the transforms to one anatomical image, so each group has its own
    atlas_configs_by_anat = {}
    for anat_num, (dwi_input, anat_input_file) in enumerate(dwis_and_anats):
        anat_key = _get_anat_key(dwi_input, anat_input_file)
        if anat_key in highres_anat_wfs:
            # Skip if we've already processed this anatomical file
            continue

        # session_id should be None if no anatomical file is found,
        # Query.NONE if there is a file but no session is specified,
        # and [session_id, Query.NONE] if there is a file and a session is specified.
        if anat_input_file is None:
            # collect_anatomical_data collects nothing for a session filter of None, but
            # FreeSurfer data may still be session-specific, so the DWI's own session is
            # used to look up the FreeSurfer directory.
            _session_filter = None
            dwi_session = dwi_input.entities.get('session')
            _fs_session_filter = [dwi_session, Query.NONE] if dwi_session else Query.NONE
            anat_label = 'DWIs without an anatomical image'
            if dwi_session:
                anat_label += f' (session {dwi_session})'
        elif 'session' not in anat_input_file.entities:
            _session_filter = _fs_session_filter = Query.NONE
            anat_label = anat_key
        else:
            _session_filter = _fs_session_filter = [
                anat_input_file.entities['session'],
                Query.NONE,
            ]
            anat_label = anat_key

        anat_data, highres_anat_statuses[anat_key] = collect_anatomical_data(
            layout=config.execution.layout,
            subject_id=subject_id,
            session_id=_session_filter,
            needs_anat_transform=bool(config.execution.atlases),
            bids_filters=config.execution.bids_filters or {},
        )

        # The dataset's template transforms are only needed here, to choose atlases with
        template_xfm_edges = highres_anat_statuses[anat_key].pop(
            'template_xfm_edges',
            [],
        )

        config.loggers.workflow.info(
            f'Anatomical data available for {anat_label}:\n'
            f'{yaml.dump(anat_data, default_flow_style=False, indent=4)}'
        )
        highres_anat_wfs[anat_key], highres_anat_statuses[anat_key] = (
            init_highres_recon_anatomical_wf(
                subject_id=subject_id,
                session_id=_fs_session_filter,
                extras_to_make=spec.get('anatomical', []),
                status=highres_anat_statuses[anat_key],
                name=f'recon_anatomical_wf_{anat_num}',
            )
        )
        if anat_data:
            # An IdentityInterface needs at least one field, so only create the ingress node
            # when some anatomical data were collected.
            anat_ingress_nodes[anat_key] = pe.Node(
                niu.IdentityInterface(fields=list(anat_data.keys())),
                name=f'anat_ingress_node_{anat_num}',
            )
        for key, value in anat_data.items():
            config.loggers.workflow.info(f'{key} ({type(key)}): {value} ({type(value)})')
            anat_ingress_nodes[anat_key].set_input(key, value)
            workflow.connect([
                (anat_ingress_nodes[anat_key], highres_anat_wfs[anat_key], [
                    (key, f'inputnode.{key}')]),
            ])  # fmt:skip

        # Configure atlases _per_ anatomical workflow
        atlas_configs = {}
        if config.execution.atlases:
            atlas_output_dir = os.path.join(config.execution.output_dir, 'sourcedata', 'atlases')
            os.makedirs(atlas_output_dir, exist_ok=True)

            if not template_xfm_edges:
                raise ValueError(
                    'Atlases were requested, but the input dataset has no transforms '
                    f'between a template and the anatomical space for {anat_label}.'
                )

            # Collect atlases across datasets, including built-in atlases.
            # Each atlas is taken from the template with the shortest chain of transforms
            # to the anatomical space, and carries that chain. Atlases are only ever
            # written in the space of the DWI, so the output spaces only break ties, in the
            # order they were requested, for example between the MNIInfant and
            # MNI152NLin2009cAsym copies of an atlas for infant data normalized to both.
            # config.execution.atlases holds --atlases tokens, whose selectors restrict
            # the copies an atlas may be taken from; the configs are keyed by atlas name.
            atlas_configs = collect_atlases(
                datasets=config.execution.datasets,
                atlases=config.execution.atlases,
                bids_filters=config.execution.bids_filters or {},
                xfm_edges=template_xfm_edges,
                preferred_spaces=config.workflow.output_space_specs(),
            )

            # Write template-space atlases to sourcedata
            for atlas_name, atlas_config in atlas_configs.items():
                # Node is named datasink_ instead of ds_ so no clean_datasinks step will affect it.
                # XXX: We should pass the outputs from these datasinks to any steps that use the
                # atlases in order to track Sources.
                ds_atlas_orig = pe.Node(
                    CopyAtlas(
                        in_file=atlas_config['image'],
                        name_source=atlas_config['image'],
                        output_dir=atlas_output_dir,
                        atlas=atlas_name,
                        meta_dict=atlas_config['metadata'],
                    ),
                    name=f'datasink_atlas_orig_{atlas_name}_{anat_num}',
                )
                workflow.add_nodes([ds_atlas_orig])

                ds_atlas_labels_orig = pe.Node(
                    CopyAtlas(
                        in_file=atlas_config['labels'],
                        name_source=atlas_config['labels'],
                        output_dir=atlas_output_dir,
                        atlas=atlas_name,
                    ),
                    name=f'datasink_atlas_labels_orig_{atlas_name}_{anat_num}',
                )
                workflow.add_nodes([ds_atlas_labels_orig])

        atlas_configs_by_anat[anat_key] = atlas_configs

    config.loggers.workflow.info(f'Found {len(anat_input_files)} high-res anatomicals to process')

    # Each template-space grid is made from one preprocessed DWI only, the one with the
    # highest resolution, when QSIPrep wrote a DWI at several resolutions.
    template_plans = {}
    template_decisions = []
    if any(node.get('action') == 'template_map' for node in spec.get('nodes', [])):
        template_plans, template_decisions = _plan_template_sources(
            dwis_and_anats,
            highres_anat_statuses,
        )
        for decision in template_decisions:
            config.loggers.workflow.log(25, describe_template_decision(decision))

    # create a processing pipeline for the dwis in each session
    dwi_recon_wfs = {}
    dwi_anat_wfs = {}
    recon_full_inputs = {}
    dwi_ingress_nodes = {}
    dwi_files = [pair[0].path for pair in dwis_and_anats]
    for dwi_input, anat_input in dwis_and_anats:
        dwi_file = dwi_input.path
        anat_key = _get_anat_key(dwi_input, anat_input)
        wf_name = _get_wf_name(dwi_file)

        # Get the preprocessed DWI and all the related preprocessed images
        dwi_ingress_nodes[dwi_file] = pe.Node(
            QSIPrepDWIIngress(dwi_file=dwi_file),
            name=f'{wf_name}_ingressed_dwi_data',
        )

        # Create scan-specific anatomical data (mask, atlas configs, odf ROIs for reports)
        dwi_anat_wfs[dwi_file], dwi_available_anatomical_data = init_dwi_recon_anatomical_workflow(
            atlas_configs=atlas_configs_by_anat[anat_key],
            prefer_dwi_mask=False,
            needs_anat_transform=bool(config.execution.atlases),
            extras_to_make=spec.get('anatomical', []),
            name=f'{wf_name}_dwi_specific_anat_wf',
            **highres_anat_statuses[anat_key],
        )
        inputs_dict = {
            'dwi_file': dwi_file,
            'dwi_metadata': config.execution.layout.get_metadata(dwi_file),
            **dwi_available_anatomical_data,
        }
        # The template spaces this DWI's scalar maps are warped to, and those made from
        # another resolution of the same DWI instead
        inputs_dict.update(template_plans.get(dwi_file, {}))

        # Load bval file and determine number of shells
        bval_file = config.execution.layout.get_bval(dwi_file)
        shell_scheme = _classify_shell_scheme(bval_file, 5)
        inputs_dict['shell_scheme'] = shell_scheme

        # This node holds all the inputs that will go to the recon workflow.
        # It is the definitive place to check what the input files are
        recon_full_inputs[dwi_file] = pe.Node(
            ReconWorkflowInputs(),
            name=f'{wf_name}_recon_inputs',
        )

        # This is the actual recon workflow for this dwi file
        dwi_recon_wfs[dwi_file] = init_dwi_recon_workflow(
            inputs_dict=inputs_dict,
            workflow_spec=spec,
            name=f'{wf_name}_recon_wf',
        )

        # Connect the collected diffusion data (gradients, etc) to the inputnode
        workflow.connect([
            # The dwi data
            (dwi_ingress_nodes[dwi_file], recon_full_inputs[dwi_file], [
                (trait, trait) for trait in qsiprep_output_names
            ]),

            # Session-specific anatomical data
            (dwi_ingress_nodes[dwi_file], dwi_anat_wfs[dwi_file], [
                (trait, f'inputnode.{trait}') for trait in qsiprep_output_names
            ]),

            # subject dwi-specific anatomical to a special node in recon_full_inputs so
            # we have a record of what went in. Otherwise it would be lost in an IdentityInterface
            (dwi_anat_wfs[dwi_file], recon_full_inputs[dwi_file], [
                (f'outputnode.{trait}', trait) for trait in recon_workflow_anatomical_input_fields
            ]),

            # send the recon_full_inputs to the dwi recon workflow
            (recon_full_inputs[dwi_file], dwi_recon_wfs[dwi_file], [
                (trait, f'inputnode.{trait}') for trait in recon_workflow_input_fields
            ]),

            (highres_anat_wfs[anat_key], dwi_anat_wfs[dwi_file], [
                (f'outputnode.{trait}', f'inputnode.{trait}')
                for trait in anatomical_workflow_outputs
            ]),
        ])  # fmt:skip

    # Preprocessing of anatomical data (includes possible registration template)
    dwi_basename = fix_multi_T1w_source_name(dwi_files)

    about = pe.Node(
        AboutSummary(
            version=config.environment.version,
            command=' '.join(sys.argv),
        ),
        name='about',
        run_without_submitting=True,
    )
    anat_files = [f for f in anat_input_files if f is not None]
    t1w_files = sorted({f.path for f in anat_files if f.entities.get('suffix') == 'T1w'})
    t2w_files = sorted({f.path for f in anat_files if f.entities.get('suffix') == 'T2w'})
    summary = pe.Node(
        SubjectSummary(
            subject_id=subject_id,
            subjects_dir=config.execution.fs_subjects_dir,
            std_spaces=_summarize_output_spaces(highres_anat_statuses.values()),
            nstd_spaces=[],
            template_sources=[describe_template_decision(d) for d in template_decisions],
            dwi=dwi_files,
            t1w=t1w_files,
            t2w=t2w_files,
        ),
        name='summary',
        run_without_submitting=True,
    )

    suffix_dirs = []
    for qsirecon_suffix in config.workflow.qsirecon_suffixes:
        suffix_dir = str(
            config.execution.output_dir / 'derivatives' / f'qsirecon-{qsirecon_suffix}'
        )
        suffix_dirs.append(suffix_dir)

    ds_report_about = pe.MapNode(
        DerivativesDataSink(
            source_file=dwi_basename,
            datatype='figures',
            desc='about',
            suffix='T1w',
        ),
        name='ds_report_about',
        run_without_submitting=True,
        iterfield=['base_directory'],
    )
    ds_report_about.inputs.base_directory = suffix_dirs
    workflow.connect([(about, ds_report_about, [('out_report', 'in_file')])])

    ds_report_summary = pe.MapNode(
        DerivativesDataSink(
            source_file=dwi_basename,
            datatype='figures',
            desc='summary',
            suffix='T1w',
        ),
        name='ds_report_summary',
        run_without_submitting=True,
        iterfield=['base_directory'],
    )
    ds_report_summary.inputs.base_directory = suffix_dirs
    workflow.connect([(summary, ds_report_summary, [('out_report', 'in_file')])])

    # Fill-in datasinks of reportlets seen so far
    for node in workflow.list_node_names():
        if node.split('.')[-1].startswith('ds_report'):
            workflow.get_node(node).inputs.datatype = 'figures'

    return workflow


def _summarize_output_spaces(statuses):
    """Name every requested output space and resolution, for the subject summary.

    Parameters
    ----------
    statuses : iterable of :obj:`dict`
        The anatomical statuses of the subject, each of which may hold the output
        spaces that were resolved for it under ``output_space_xfms``.

    Returns
    -------
    names : :obj:`list` of :obj:`str`
        One name per space and resolution, such as ``MNI152NLin2009cAsym (res-2mm)``,
        in the order requested. A cohort is appended to its template as ``+<cohort>``.
        When no transforms were found, so that nothing was resolved, the spaces are
        named as they were requested.
    """
    from ..utils.spaces import SpaceSpec

    specs = [
        SpaceSpec.from_token(space_xfms['token'])
        for status in statuses
        for space_xfms in status.get('output_space_xfms') or []
    ]
    if not specs:
        specs = config.workflow.output_space_specs()

    names = []
    for spec in specs:
        name = spec.fullname
        if spec.res_label:
            name += f' (res-{spec.res_label})'

        if name not in names:
            names.append(name)

    return names


def _plan_template_sources(dwis_and_anats, statuses):
    """Choose which preprocessed DWI each template-space output grid is made from.

    DWIs that differ only in their ``res`` entity, such as the ``res-nativemin`` and
    ``res-2mm`` outputs QSIPrep wrote for one acquisition, are compared by the voxel size
    in their headers. See :func:`~qsirecon.utils.spaces.assign_template_sources`.

    Parameters
    ----------
    dwis_and_anats : :obj:`list` of :obj:`tuple`
        The subject's DWIs, as :obj:`bids.layout.BIDSFile`, each with its anatomical image.
    statuses : :obj:`dict`
        The anatomical status of each anatomical workflow, by its key
        (:func:`_get_anat_key`), with the output spaces resolved for it.

    Returns
    -------
    plans : :obj:`dict`
        By DWI path, the ``output_space_xfms`` and ``template_map_skipped`` entries of
        its ``inputs_dict``.
    decisions : :obj:`list` of :obj:`dict`
        One entry per output that more than one DWI or output space could have made.
    """
    import nibabel as nb

    from ..utils.spaces import assign_template_sources

    dwis = []
    for dwi_input, anat_input in dwis_and_anats:
        status = statuses[_get_anat_key(dwi_input, anat_input)]
        group = tuple(
            sorted((key, str(value)) for key, value in dwi_input.entities.items() if key != 'res')
        )
        dwis.append(
            {
                'path': dwi_input.path,
                'group': group,
                'zooms': nb.load(dwi_input.path).header.get_zooms()[:3],
                'output_space_xfms': status.get('output_space_xfms') or [],
            }
        )

    return assign_template_sources(dwis)


def _get_wf_name(dwi_file):
    _, fname, _ = split_filename(dwi_file)
    tokens = fname.split('_')
    return '_'.join(tokens[:-1]).replace('-', '_')


def _get_anat_key(dwi_input, anat_input):
    """Key identifying the subject-level anatomical workflow a DWI uses.

    DWIs paired with the same anatomical image share one workflow.
    DWIs without an anatomical image share one workflow per session, because FreeSurfer
    data may still be session-specific.

    Parameters
    ----------
    dwi_input : :obj:`bids.layout.BIDSFile`
        The preprocessed DWI.
    anat_input : :obj:`bids.layout.BIDSFile` or None
        The anatomical image paired with the DWI by
        :func:`~qsirecon.utils.bids.get_iterable_dwis_and_anats`.

    Returns
    -------
    :obj:`str` or :obj:`tuple`
        The anatomical image's path, or ``('no-anat', session)`` when there is none.
    """
    if anat_input is not None:
        return anat_input.path
    return ('no-anat', dwi_input.entities.get('session'))


def _load_recon_spec(spec_name):
    from copy import deepcopy

    from ..utils.misc import load_yaml
    from ..utils.sloppy_recon import make_sloppy

    prepackaged_dir = load_data('pipelines')
    prepackaged = [
        os.path.split(fname)[1][:-5] for fname in glob(os.path.join(prepackaged_dir, '*.yaml'))
    ]
    if os.path.exists(spec_name):
        recon_spec = spec_name
    elif spec_name in prepackaged:
        recon_spec = os.path.join(prepackaged_dir, f'{spec_name}.yaml')
    else:
        raise Exception(f'{spec_name} is not a file that exists or in {prepackaged}')

    if recon_spec.endswith('.json'):
        with open(recon_spec) as f:
            try:
                spec = json.load(f)
            except Exception:
                raise Exception('Unable to read JSON spec. Check the syntax.')
    else:
        try:
            spec = load_yaml(recon_spec)
        except Exception:
            raise Exception('Unable to read YAML spec. Check the syntax.')

    if config.execution.sloppy:
        config.loggers.workflow.warning('Forcing reconstruction to use unrealistic parameters')
        spec = make_sloppy(spec)

    # Expand any "scalars_from" lists into separate nodes
    orig_spec = deepcopy(spec)
    spec['nodes'] = []
    for node in orig_spec['nodes']:
        if 'scalars_from' in node.keys() and isinstance(node['scalars_from'], list):
            for scalar_source in node['scalars_from']:
                new_node = node.copy()
                new_node['name'] = f'{node["name"]}_{scalar_source}'
                new_node['scalars_from'] = scalar_source
                if 'qsirecon_suffix' not in new_node.keys():
                    # Infer the suffix from the source node
                    for temp_node in spec['nodes']:
                        if temp_node['name'] == scalar_source:
                            new_node['qsirecon_suffix'] = temp_node['qsirecon_suffix']
                            continue

                spec['nodes'].append(new_node)
        else:
            spec['nodes'].append(node)

    return spec
