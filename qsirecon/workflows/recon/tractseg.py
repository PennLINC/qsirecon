"""
TractSeg bundle segmentation and tracking
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

"""

import nipype.interfaces.utility as niu
import nipype.pipeline.engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces.bids import DerivativesDataSink
from ...interfaces.interchange import recon_workflow_input_fields
from ...interfaces.mrtrix import SH2Peaks
from ...interfaces.tractseg import OUTPUT_TYPES as NETWORK_OUTPUT_TYPES
from ...interfaces.tractseg import TRACT_DEFINITIONS, TractSeg, TractSegTracking
from ...utils.bids import clean_datasinks
from ...utils.misc import remove_non_alphanumeric

# TractSeg's networks predict the first three; tracking runs on the TOMs
OUTPUT_TYPES = (*NETWORK_OUTPUT_TYPES, 'tracking')
DEFAULT_OUTPUT_TYPES = ('tract_segmentation', 'endings_segmentation')
# The output types each output type needs
OUTPUT_DEPENDENCIES = {
    # TOMs are masked by the (dilated) bundle masks
    'TOM': ('tract_segmentation',),
    # Streamlines follow the TOMs, stay in the bundle masks and end in the bundle end masks
    'tracking': ('tract_segmentation', 'endings_segmentation', 'TOM'),
}
# The "param" entity of each output type's file
OUTPUT_PARAMS = {
    'tract_segmentation': 'tracts',
    'endings_segmentation': 'endings',
    'TOM': 'tom',
}
# Memory each output type needs. TractSeg predicts on a 144-voxel cube whatever the size of the
# data, so the segmentations barely depend on it: with TractSeg 2.10, endings_segmentation
# peaked at 8.4 GB on a 55x66x56 grid and 8.7 GB on a 154x185x157 grid, and
# tract_segmentation at 4.8 GB.
# TOMs (216 float32 volumes) grow with the grid: 3.5 GB on 55x66x56, 4.3 GB on 96x116x98 and
# 7.9 GB on 154x185x157. Tracking peaked at 0.8-1.1 GB on the same grids.
MEM_GB = {
    'tract_segmentation': 5,
    'endings_segmentation': 9,
    'TOM': 8,
    'tracking': 2,
}
OUTPUT_DESCRIPTIONS = {
    'tract_segmentation': 'white matter bundles',
    'endings_segmentation': (
        'the start and end regions of white matter bundles (@tractseg_endings)'
    ),
}
DEFAULT_NR_FIBERS = 2000


def _check_params(params):
    """Validate the recon spec parameters of a TractSeg node and fill in defaults."""
    known = {'output_types', 'tract_definition', 'get_probabilities', 'nr_fibers'}
    unknown = sorted(set(params) - known)
    if unknown:
        raise ValueError(f'Unknown TractSeg parameters: {", ".join(unknown)}.')

    output_types = params.get('output_types', list(DEFAULT_OUTPUT_TYPES))
    if isinstance(output_types, str):
        output_types = [output_types]

    output_types = list(dict.fromkeys(output_types))
    bad_types = sorted(set(output_types) - set(OUTPUT_TYPES))
    if bad_types or not output_types:
        raise ValueError(
            f'TractSeg "output_types" must be one or more of {", ".join(OUTPUT_TYPES)}, '
            f'not {output_types}.'
        )

    tract_definition = params.get('tract_definition', 'TractQuerier+')
    if tract_definition not in TRACT_DEFINITIONS:
        raise ValueError(
            f'TractSeg "tract_definition" must be one of {", ".join(TRACT_DEFINITIONS)}, '
            f'not "{tract_definition}".'
        )

    # Only bundle segmentation has a network trained on the XTRACT bundles
    not_xtract = [
        output_type for output_type in output_types if output_type != 'tract_segmentation'
    ]
    if tract_definition == 'xtract' and not_xtract:
        raise ValueError(
            'TractSeg can only segment bundles with the XTRACT bundle definitions. '
            f'Remove {", ".join(not_xtract)} from "output_types" to use "xtract".'
        )

    for output_type, dependencies in OUTPUT_DEPENDENCIES.items():
        missing = [dep for dep in dependencies if dep not in output_types]
        if output_type in output_types and missing:
            raise ValueError(
                f'TractSeg "{output_type}" needs {", ".join(missing)} in "output_types" too.'
            )

    get_probabilities = params.get('get_probabilities', False)
    if not isinstance(get_probabilities, bool):
        raise ValueError(
            f'TractSeg "get_probabilities" must be true or false, not "{get_probabilities}".'
        )

    if get_probabilities and 'TOM' in output_types:
        raise ValueError(
            'TractSeg TOMs and tracking need binary bundle masks, so "get_probabilities" '
            'must be false when "output_types" includes TOM.'
        )

    nr_fibers = params.get('nr_fibers', DEFAULT_NR_FIBERS)
    if 'nr_fibers' in params and 'tracking' not in output_types:
        raise ValueError('TractSeg "nr_fibers" is only used if "output_types" includes tracking.')

    if isinstance(nr_fibers, bool) or not isinstance(nr_fibers, int) or nr_fibers < 1:
        raise ValueError(f'TractSeg "nr_fibers" must be a positive integer, not "{nr_fibers}".')

    return output_types, tract_definition, get_probabilities, nr_fibers


def init_tractseg_wf(inputs_dict, name='tractseg', qsirecon_suffix='', params={}):
    """Segment white matter bundles with TractSeg, and optionally track them.

    TractSeg runs on the three largest peaks of the white matter FODs in each voxel,
    so this workflow needs FODs from an upstream MRtrix3 ``csd`` node.
    TractSeg runs on the CPU.

    Inputs

        fod_sh_mif
            White matter FODs (spherical harmonic coefficients) from an MRtrix3 ``csd`` node.
        dwi_mask
            Brain mask on the DWI grid.

    Outputs

        peaks_file
            The three largest FOD peaks in each voxel, as TractSeg's input.
        tract_segmentation
            4D image with one volume per bundle, if requested.
        endings_segmentation
            4D image with one volume per bundle end, if requested.
        TOM
            4D image with three volumes (a direction) per bundle, if requested.
        tck_files
            With ``tracking``: the TCK file of each bundle that has streamlines
            (all 72 are written, empty or not).
        bundle_names
            With ``tracking``: the bundle of each file in ``tck_files``.

    Params

        output_types: list of str
            What to compute: ``tract_segmentation`` (bundles), ``endings_segmentation``
            (bundle ends), ``TOM`` (tract orientation maps, which need ``tract_segmentation``)
            and ``tracking`` (bundle-specific tractograms, which need the other three).
            Default: ``tract_segmentation`` and ``endings_segmentation``.
        tract_definition: str
            ``TractQuerier+`` (72 bundles, the default) or ``xtract``
            (only for ``tract_segmentation``).
        get_probabilities: bool
            Write probability maps instead of binary masks. Default: false.
            Not with ``TOM``, which needs binary masks.
        nr_fibers: int
            Number of streamlines per bundle for ``tracking``. Default: 2000.
    """
    output_types, tract_definition, get_probabilities, nr_fibers = _check_params(params)
    omp_nthreads = config.nipype.omp_nthreads

    workflow = Workflow(name=name)
    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    definition_str = (
        'the XTRACT bundle definitions (@xtract)'
        if tract_definition == 'xtract'
        else 'the TractQuerier+ bundle definitions'
    )
    segmented = ' and '.join(
        OUTPUT_DESCRIPTIONS[output_type]
        for output_type in output_types
        if output_type in OUTPUT_DESCRIPTIONS
    )
    workflow.__desc__ = (
        f'\n\n#### TractSeg{suffix_str}\n\n'
        'The three largest peaks of the white matter FODs in each voxel were extracted with '
        f'`sh2peaks` (@mrtrix3). TractSeg (@tractseg) segmented {segmented} from these peaks, '
        f'using its pretrained networks for {definition_str}.'
    )
    if get_probabilities:
        workflow.__desc__ += ' Probability maps were saved without postprocessing.'

    if 'TOM' in output_types:
        workflow.__desc__ += (
            ' TractSeg also predicted a tract orientation map (TOM; @tractseg_tom) for each '
            'bundle from the same peaks: the direction of the bundle in each voxel of its '
            'bundle mask, dilated by one voxel.'
        )

    if 'tracking' in output_types:
        workflow.__desc__ += (
            " Each bundle was then tracked on its TOM with TractSeg's probabilistic tracking "
            '(@tractseg_endings): streamlines were seeded in the bundle mask and kept if they '
            "stayed in it and ended in the bundle's two end regions, "
            f'until {nr_fibers} streamlines were found for each bundle.'
        )

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields + ['fod_sh_mif']),
        name='inputnode',
    )
    # tck_files and bundle_names (the tractograms with streamlines) are the fields bundle_map
    # nodes use, as for DSI Studio's AutoTrack
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'peaks_file',
                'recon_scalars',
                *NETWORK_OUTPUT_TYPES,
                'tck_files',
                'bundle_names',
            ],
        ),
        name='outputnode',
    )
    outputnode.inputs.recon_scalars = []

    extract_peaks = pe.Node(
        SH2Peaks(num=3, nthreads=omp_nthreads),
        name='extract_peaks',
        n_procs=omp_nthreads,
    )
    workflow.connect([
        (inputnode, extract_peaks, [
            ('fod_sh_mif', 'in_file'),
            ('dwi_mask', 'mask_file'),
        ]),
        (extract_peaks, outputnode, [('out_file', 'peaks_file')]),
    ])  # fmt:skip

    if qsirecon_suffix:
        ds_peaks = pe.Node(
            DerivativesDataSink(
                dismiss_entities=('desc',),
                model='tractseg',
                param='peaks',
                suffix='dwimap',
                extension='.nii.gz',
                compress=True,
            ),
            name='ds_tractseg_peaks',
            run_without_submitting=True,
        )
        workflow.connect([(extract_peaks, ds_peaks, [('out_file', 'in_file')])])

    run_nodes = {}
    for output_type in output_types:
        if output_type not in NETWORK_OUTPUT_TYPES:
            continue

        run_tractseg = run_nodes[output_type] = pe.Node(
            TractSeg(
                output_type=output_type,
                tract_definition=tract_definition,
                get_probabilities=get_probabilities,
                nr_cpus=omp_nthreads,
            ),
            name=f'run_{output_type}',
            n_procs=omp_nthreads,
            mem_gb=MEM_GB[output_type],
        )
        workflow.connect([
            (extract_peaks, run_tractseg, [('out_file', 'peaks_file')]),
            (run_tractseg, outputnode, [('out_file', output_type)]),
        ])  # fmt:skip

        if qsirecon_suffix:
            # TOMs are directions, like the peaks
            suffix = 'probseg' if get_probabilities else 'mask'
            if output_type == 'TOM':
                suffix = 'dwimap'

            ds_seg = pe.Node(
                DerivativesDataSink(
                    dismiss_entities=('desc',),
                    model='tractseg',
                    bundles=tract_definition.replace('+', '').lower(),
                    param=OUTPUT_PARAMS[output_type],
                    suffix=suffix,
                    extension='.nii.gz',
                    compress=True,
                ),
                name=f'ds_tractseg_{output_type}',
                run_without_submitting=True,
            )
            workflow.connect([
                (run_tractseg, ds_seg, [
                    ('out_file', 'in_file'),
                    ('metadata', 'meta_dict'),
                ]),
            ])  # fmt:skip

    if 'TOM' in run_nodes:
        workflow.connect([
            (run_nodes['tract_segmentation'], run_nodes['TOM'], [
                ('out_file', 'tract_segmentation_file'),
            ]),
        ])  # fmt:skip

    if 'tracking' in output_types:
        _add_tracking(workflow, run_nodes, outputnode, nr_fibers, qsirecon_suffix)

    return clean_datasinks(workflow, qsirecon_suffix)


def _add_tracking(workflow, run_nodes, outputnode, nr_fibers, qsirecon_suffix):
    """Track every bundle on its TOM, and write one TCK file per bundle."""
    omp_nthreads = config.nipype.omp_nthreads
    run_tracking = pe.Node(
        TractSegTracking(nr_fibers=nr_fibers, nr_cpus=omp_nthreads),
        name='run_tracking',
        n_procs=omp_nthreads,
        mem_gb=MEM_GB['tracking'],
    )
    workflow.connect([
        (run_nodes['TOM'], run_tracking, [('out_file', 'tom_file')]),
        (run_nodes['tract_segmentation'], run_tracking, [
            ('out_file', 'tract_segmentation_file'),
        ]),
        (run_nodes['endings_segmentation'], run_tracking, [
            ('out_file', 'endings_segmentation_file'),
        ]),
        (run_tracking, outputnode, [
            ('found_files', 'tck_files'),
            ('found_bundle_names', 'bundle_names'),
        ]),
    ])  # fmt:skip

    if not qsirecon_suffix:
        return

    # BIDS entity values are alphanumeric (CST_left becomes CSTleft)
    clean_bundle_names = pe.MapNode(
        niu.Function(
            input_names=['input_string'],
            output_names=['bundle'],
            function=remove_non_alphanumeric,
        ),
        name='clean_tractseg_bundle_names',
        iterfield=['input_string'],
    )
    ds_tracking = pe.MapNode(
        DerivativesDataSink(
            dismiss_entities=('desc',),
            model='tractseg',
            bundles='tractquerier',
            suffix='streamlines',
            extension='.tck.gz',
            compress=True,
        ),
        iterfield=['in_file', 'bundle'],
        name='ds_tractseg_tracking',
        run_without_submitting=True,
    )
    workflow.connect([
        (run_tracking, clean_bundle_names, [('bundle_names', 'input_string')]),
        (run_tracking, ds_tracking, [('out_files', 'in_file')]),
        (clean_bundle_names, ds_tracking, [('bundle', 'bundle')]),
    ])  # fmt:skip
