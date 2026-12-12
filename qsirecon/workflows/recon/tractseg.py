"""
TractSeg bundle segmentation and tractography
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

"""

import nipype.interfaces.utility as niu
import nipype.pipeline.engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces.bids import DerivativesDataSink
from ...interfaces.interchange import recon_workflow_input_fields
from ...interfaces.mrtrix import SH2Peaks
from ...interfaces.tractseg import (
    OUTPUT_TYPES,
    TRACT_DEFINITIONS,
    TRACTSEG_TRACKING_ALGORITHMS,
    TractSeg,
    TractSegTracking,
)
from ...utils.bids import clean_datasinks
from ...utils.misc import remove_non_alphanumeric

DEFAULT_OUTPUT_TYPES = ('tract_segmentation', 'endings_segmentation', 'TOM')
REQUIRED_TRACKING_OUTPUTS = ('tract_segmentation', 'endings_segmentation', 'TOM')
# The "param" entity of each output type's file
OUTPUT_PARAMS = {
    'tract_segmentation': 'tracts',
    'endings_segmentation': 'endings',
    'TOM': 'tom',
}
# Memory each output type needs. TractSeg predicts on a 144-voxel cube whatever the size of the
# data, so these barely depend on it: with TractSeg 2.10, endings_segmentation peaked at 8.4 GB
# on a 55x66x56 grid and 8.7 GB on a 154x185x157 grid, and tract_segmentation at 4.8 GB.
# TOM runs part-by-part (18 bundles / 54 volumes per part) in single-orientation mode.
MEM_GB = {
    'tract_segmentation': 5,
    'endings_segmentation': 9,
    'TOM': 8,
}
OUTPUT_DESCRIPTIONS = {
    'tract_segmentation': 'white matter bundles',
    'endings_segmentation': (
        'the start and end regions of white matter bundles (@tractseg_endings)'
    ),
    'TOM': 'tract orientation maps (TOMs; @tractseg_endings)',
}
ALLOWED_PARAMS = {
    'output_types',
    'tract_definition',
    'get_probabilities',
    'tom_dilation',
    'do_tracking',
    'tracking_algorithm',
    'nr_fibers',
    'tracking_dilation',
    'filter_by_endpoints',
    'bundles',
}


def _check_params(params):
    """Validate the recon spec parameters of a TractSeg node and fill in defaults."""
    unknown = sorted(set(params) - ALLOWED_PARAMS)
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

    if tract_definition == 'xtract' and (
        'endings_segmentation' in output_types or 'TOM' in output_types
    ):
        raise ValueError(
            'TractSeg only supports "endings_segmentation" and "TOM" with the '
            'TractQuerier+ bundle definitions. Remove them from "output_types" to use "xtract".'
        )

    if 'TOM' in output_types and 'tract_segmentation' not in output_types:
        raise ValueError(
            'TractSeg "TOM" requires "tract_segmentation" in "output_types" to mask the TOMs.'
        )

    get_probabilities = params.get('get_probabilities', False)
    if not isinstance(get_probabilities, bool):
        raise ValueError(
            f'TractSeg "get_probabilities" must be true or false, not "{get_probabilities}".'
        )

    tom_dilation = params.get('tom_dilation', 1)
    if isinstance(tom_dilation, bool) or not isinstance(tom_dilation, int) or tom_dilation < 0:
        raise ValueError(
            f'TractSeg "tom_dilation" must be a non-negative integer, not "{tom_dilation}".'
        )

    default_tracking = all(out_type in output_types for out_type in REQUIRED_TRACKING_OUTPUTS)
    do_tracking = params.get('do_tracking', default_tracking)
    if not isinstance(do_tracking, bool):
        raise ValueError(f'TractSeg "do_tracking" must be true or false, not "{do_tracking}".')

    if do_tracking:
        missing_for_tracking = [t for t in REQUIRED_TRACKING_OUTPUTS if t not in output_types]
        if missing_for_tracking:
            raise ValueError(
                'TractSeg "do_tracking" requires "tract_segmentation", '
                '"endings_segmentation", and "TOM" in "output_types" '
                f'(missing: {", ".join(missing_for_tracking)}).'
            )

    tracking_algorithm = params.get('tracking_algorithm', 'prob')
    if tracking_algorithm not in TRACTSEG_TRACKING_ALGORITHMS:
        raise ValueError(
            'TractSeg "tracking_algorithm" must be one of '
            f'{", ".join(TRACTSEG_TRACKING_ALGORITHMS)}, not "{tracking_algorithm}".'
        )

    nr_fibers = params.get('nr_fibers', 2000)
    if isinstance(nr_fibers, bool) or not isinstance(nr_fibers, int) or nr_fibers <= 0:
        raise ValueError(f'TractSeg "nr_fibers" must be a positive integer, not "{nr_fibers}".')

    tracking_dilation = params.get('tracking_dilation', 0)
    if (
        isinstance(tracking_dilation, bool)
        or not isinstance(tracking_dilation, int)
        or tracking_dilation < 0
    ):
        raise ValueError(
            'TractSeg "tracking_dilation" must be a non-negative integer, '
            f'not "{tracking_dilation}".'
        )

    filter_by_endpoints = params.get('filter_by_endpoints', True)
    if not isinstance(filter_by_endpoints, bool):
        raise ValueError(
            f'TractSeg "filter_by_endpoints" must be true or false, not "{filter_by_endpoints}".'
        )

    bundles = params.get('bundles', None)
    if bundles is not None:
        if isinstance(bundles, str):
            bundles = [bundles]
        if (
            not isinstance(bundles, list)
            or not bundles
            or not all(isinstance(b, str) and b for b in bundles)
        ):
            raise ValueError(
                f'TractSeg "bundles" must be a non-empty list of bundle names, not {bundles!r}.'
            )
        bundles = list(dict.fromkeys(bundles))

    return {
        'output_types': output_types,
        'tract_definition': tract_definition,
        'get_probabilities': get_probabilities,
        'tom_dilation': tom_dilation,
        'do_tracking': do_tracking,
        'tracking_algorithm': tracking_algorithm,
        'nr_fibers': nr_fibers,
        'tracking_dilation': tracking_dilation,
        'filter_by_endpoints': filter_by_endpoints,
        'bundles': bundles,
    }


def _format_list(items):
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f'{items[0]} and {items[1]}'
    return f'{", ".join(items[:-1])}, and {items[-1]}'


def init_tractseg_wf(inputs_dict, name='tractseg', qsirecon_suffix='', params={}):
    """Segment white matter bundles, estimate TOMs, and run bundle tractography with TractSeg.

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
            4D image with 3 peak-vector volumes per bundle, if requested.
        tck_files
            List of per-bundle ``.tck`` streamline files, if tracking is enabled.
        bundle_names
            List of bundle names corresponding to ``tck_files``, if tracking is enabled.

    Params

        output_types: list of str
            What to compute: ``tract_segmentation`` (bundles), ``endings_segmentation``
            (bundle ends), and/or ``TOM`` (tract orientation maps). Default: all three.
        tract_definition: str
            ``TractQuerier+`` (72 bundles, the default) or ``xtract``
            (only for ``tract_segmentation``).
        get_probabilities: bool
            Write probability maps instead of binary masks for segmentations. Default: false.
        tom_dilation: int
            Dilation applied to tract segmentations when masking TOMs. Default: 1.
        do_tracking: bool
            Run bundle-specific tractography from segmentations, endings, and TOMs.
            Default: true when all three output types are requested, false otherwise.
        tracking_algorithm: str
            ``prob`` (TractSeg probabilistic tracking, default) or ``det`` (MRtrix FACT).
        nr_fibers: int
            Number of streamlines to generate per bundle. Default: 2000.
        tracking_dilation: int
            Dilation applied to bundle and endpoint masks during tracking. Default: 0.
        filter_by_endpoints: bool
            Filter streamlines by bundle mask and endpoint masks. Default: true.
        bundles: list of str or None
            Optional subset of bundle names to track. Default: all bundles.
    """
    checked = _check_params(params)
    output_types = checked['output_types']
    tract_definition = checked['tract_definition']
    get_probabilities = checked['get_probabilities']
    tom_dilation = checked['tom_dilation']
    do_tracking = checked['do_tracking']
    tracking_algorithm = checked['tracking_algorithm']
    nr_fibers = checked['nr_fibers']
    tracking_dilation = checked['tracking_dilation']
    filter_by_endpoints = checked['filter_by_endpoints']
    bundles = checked['bundles']

    omp_nthreads = config.nipype.omp_nthreads

    workflow = Workflow(name=name)
    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    definition_str = (
        'the XTRACT bundle definitions (@xtract)'
        if tract_definition == 'xtract'
        else 'the TractQuerier+ bundle definitions'
    )
    segmented = _format_list([OUTPUT_DESCRIPTIONS[output_type] for output_type in output_types])
    workflow.__desc__ = (
        f'\n\n#### TractSeg{suffix_str}\n\n'
        'The three largest peaks of the white matter FODs in each voxel were extracted with '
        f'`sh2peaks` (@mrtrix3). TractSeg (@tractseg) computed {segmented} from these peaks, '
        f'using its pretrained networks for {definition_str}.'
    )
    if get_probabilities:
        workflow.__desc__ += ' Probability maps were saved without postprocessing.'
    if do_tracking:
        algo_str = (
            'probabilistic TOM-based tractography'
            if tracking_algorithm == 'prob'
            else 'deterministic FACT tractography'
        )
        workflow.__desc__ += (
            f' Bundle-specific {algo_str} (@tractseg_endings) was performed to generate '
            f'{nr_fibers} streamlines per bundle.'
        )

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields + ['fod_sh_mif']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'peaks_file',
                'recon_scalars',
                'tck_files',
                'bundle_names',
                *OUTPUT_TYPES,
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

    seg_nodes = {}
    for output_type in output_types:
        node_kwargs = {
            'output_type': output_type,
            'tract_definition': tract_definition,
            'get_probabilities': get_probabilities,
            'nr_cpus': omp_nthreads,
        }
        if output_type == 'TOM':
            node_kwargs['tom_dilation'] = tom_dilation

        run_tractseg = pe.Node(
            TractSeg(**node_kwargs),
            name=f'run_{output_type}',
            n_procs=omp_nthreads,
            mem_gb=MEM_GB[output_type],
        )
        seg_nodes[output_type] = run_tractseg

        workflow.connect([
            (extract_peaks, run_tractseg, [('out_file', 'peaks_file')]),
            (run_tractseg, outputnode, [('out_file', output_type)]),
        ])  # fmt:skip

        if qsirecon_suffix:
            if output_type == 'TOM':
                suffix = 'dwimap'
            else:
                suffix = 'probseg' if get_probabilities else 'mask'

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

    if 'TOM' in seg_nodes:
        workflow.connect([
            (seg_nodes['tract_segmentation'], seg_nodes['TOM'], [
                ('out_file', 'tract_segmentation_file'),
            ]),
        ])  # fmt:skip

    if do_tracking:
        tracking_bundles = bundles
        tracking_nr_fibers = nr_fibers
        if config.execution.sloppy:
            if tracking_bundles is None:
                tracking_bundles = ['AF_left', 'AF_right']
            tracking_nr_fibers = min(tracking_nr_fibers, 100)

        tracking_kwargs = {
            'algorithm': tracking_algorithm,
            'nr_fibers': tracking_nr_fibers,
            'tracking_dilation': tracking_dilation,
            'filter_by_endpoints': filter_by_endpoints,
            'nr_cpus': omp_nthreads,
        }
        if tracking_bundles is not None:
            tracking_kwargs['bundles'] = tracking_bundles

        run_tracking = pe.Node(
            TractSegTracking(**tracking_kwargs),
            name='run_tracking',
            n_procs=omp_nthreads,
            mem_gb=4,
        )
        workflow.connect([
            (extract_peaks, run_tracking, [('out_file', 'peaks_file')]),
            (seg_nodes['tract_segmentation'], run_tracking, [
                ('out_file', 'tract_segmentation_file'),
                ('bundle_names', 'bundle_names'),
            ]),
            (seg_nodes['endings_segmentation'], run_tracking, [
                ('out_file', 'endings_segmentation_file'),
                ('bundle_names', 'endings_names'),
            ]),
            (seg_nodes['TOM'], run_tracking, [('out_file', 'tom_file')]),
            (run_tracking, outputnode, [
                ('tck_files', 'tck_files'),
                ('bundle_names', 'bundle_names'),
            ]),
        ])  # fmt:skip

        if qsirecon_suffix:
            clean_bundle_names = pe.MapNode(
                niu.Function(
                    input_names=['input_string'],
                    output_names=['bundle'],
                    function=remove_non_alphanumeric,
                ),
                name='clean_bundle_names',
                iterfield=['input_string'],
            )
            ds_tckfiles = pe.MapNode(
                DerivativesDataSink(
                    dismiss_entities=('desc',),
                    suffix='streamlines',
                    model='tractseg',
                    extension='.tck.gz',
                    compress=True,
                ),
                iterfield=['in_file', 'bundle'],
                name='ds_tckfiles',
                run_without_submitting=True,
            )
            workflow.connect([
                (run_tracking, clean_bundle_names, [('bundle_names', 'input_string')]),
                (clean_bundle_names, ds_tckfiles, [('bundle', 'bundle')]),
                (run_tracking, ds_tckfiles, [('tck_files', 'in_file')]),
            ])  # fmt:skip
    else:
        outputnode.inputs.tck_files = []
        outputnode.inputs.bundle_names = []

    return clean_datasinks(workflow, qsirecon_suffix)
