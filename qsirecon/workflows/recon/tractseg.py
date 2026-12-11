"""
TractSeg bundle segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

"""

import nipype.interfaces.utility as niu
import nipype.pipeline.engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces.bids import DerivativesDataSink
from ...interfaces.interchange import recon_workflow_input_fields
from ...interfaces.mrtrix import SH2Peaks
from ...interfaces.tractseg import OUTPUT_TYPES, TRACT_DEFINITIONS, TractSeg
from ...utils.bids import clean_datasinks

DEFAULT_OUTPUT_TYPES = ('tract_segmentation', 'endings_segmentation')
# The "param" entity of each output type's file
OUTPUT_PARAMS = {
    'tract_segmentation': 'tracts',
    'endings_segmentation': 'endings',
}
# Memory each output type needs. TractSeg predicts on a 144-voxel cube whatever the size of the
# data, so these barely depend on it: with TractSeg 2.10, endings_segmentation peaked at 8.4 GB
# on a 55x66x56 grid and 8.7 GB on a 154x185x157 grid, and tract_segmentation at 4.8 GB.
MEM_GB = {
    'tract_segmentation': 5,
    'endings_segmentation': 9,
}
OUTPUT_DESCRIPTIONS = {
    'tract_segmentation': 'white matter bundles',
    'endings_segmentation': (
        'the start and end regions of white matter bundles (@tractseg_endings)'
    ),
}


def _check_params(params):
    """Validate the recon spec parameters of a TractSeg node and fill in defaults."""
    unknown = sorted(set(params) - {'output_types', 'tract_definition', 'get_probabilities'})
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

    if tract_definition == 'xtract' and 'endings_segmentation' in output_types:
        raise ValueError(
            'TractSeg can only segment bundle ends with the TractQuerier+ bundle definitions. '
            'Remove "endings_segmentation" from "output_types" to use "xtract".'
        )

    get_probabilities = params.get('get_probabilities', False)
    if not isinstance(get_probabilities, bool):
        raise ValueError(
            f'TractSeg "get_probabilities" must be true or false, not "{get_probabilities}".'
        )

    return output_types, tract_definition, get_probabilities


def init_tractseg_wf(inputs_dict, name='tractseg', qsirecon_suffix='', params={}):
    """Segment white matter bundles with TractSeg.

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

    Params

        output_types: list of str
            What to segment: ``tract_segmentation`` (bundles) and/or
            ``endings_segmentation`` (bundle ends). Default: both.
        tract_definition: str
            ``TractQuerier+`` (72 bundles, the default) or ``xtract``
            (only for ``tract_segmentation``).
        get_probabilities: bool
            Write probability maps instead of binary masks. Default: false.
    """
    output_types, tract_definition, get_probabilities = _check_params(params)
    omp_nthreads = config.nipype.omp_nthreads

    workflow = Workflow(name=name)
    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    definition_str = (
        'the XTRACT bundle definitions (@xtract)'
        if tract_definition == 'xtract'
        else 'the TractQuerier+ bundle definitions'
    )
    segmented = ' and '.join(OUTPUT_DESCRIPTIONS[output_type] for output_type in output_types)
    workflow.__desc__ = (
        f'\n\n#### TractSeg{suffix_str}\n\n'
        'The three largest peaks of the white matter FODs in each voxel were extracted with '
        f'`sh2peaks` (@mrtrix3). TractSeg (@tractseg) segmented {segmented} from these peaks, '
        f'using its pretrained networks for {definition_str}.'
    )
    if get_probabilities:
        workflow.__desc__ += ' Probability maps were saved without postprocessing.'

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields + ['fod_sh_mif']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['peaks_file', 'recon_scalars', *OUTPUT_TYPES]),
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

    for output_type in output_types:
        run_tractseg = pe.Node(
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
            ds_seg = pe.Node(
                DerivativesDataSink(
                    dismiss_entities=('desc',),
                    model='tractseg',
                    bundles=tract_definition.replace('+', '').lower(),
                    param=OUTPUT_PARAMS[output_type],
                    suffix='probseg' if get_probabilities else 'mask',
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

    return clean_datasinks(workflow, qsirecon_suffix)
