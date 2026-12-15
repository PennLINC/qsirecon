"""Whole-bundle shape metrics."""

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ...interfaces.bids import DerivativesDataSink
from ...interfaces.bundle_shape import TRX_SHAPE_SETTINGS, BundleShape
from ...interfaces.interchange import recon_workflow_input_fields
from ...utils.bids import clean_datasinks
from ...utils.misc import remove_non_alphanumeric


def init_bundle_shape_wf(inputs_dict=None, name='bundle_shape', qsirecon_suffix='', params=None):
    """Summarize bundle tractography in a TSV with one row per bundle.

    Workflow Graph
        .. workflow::
            :graph2use: orig

            from qsirecon.workflows.recon.bundle_shape import init_bundle_shape_wf
            wf = init_bundle_shape_wf()
    """
    if params:
        raise ValueError('The "bundle_shape" action does not accept parameters.')

    workflow = Workflow(name=name)
    settings = TRX_SHAPE_SETTINGS
    workflow.__desc__ = (
        '\n\n#### Bundle shape measures\n\n'
        'Whole-bundle shape measures were calculated with trx-shape [@trxshape], '
        'which implements the descriptors of Yeh [@autotrack] and follows Scilpy '
        '[@scilpy] conventions for span and end-region radius and irregularity. '
        f'Density was estimated on a world-aligned {settings["voxel"]:g} mm grid after '
        f'resampling streamlines at {settings["step"]:g} mm, with {settings["sigma"]:g} mm '
        f'Gaussian smoothing and an isolevel at {settings["threshold"] * 100:g}% of the robust '
        f'peak. Mesh components below {settings["min-component"]:g} mm³ were discarded. '
        'Quarters and ends were defined using '
        'a centroid calculated from each bundle and oriented by its first streamline. '
        'The shape measures and streamline count for each bundle were saved in a TSV file.\n'
    )
    bundle_fields = ['tck_files', 'bundle_names', 'bundle_tractogram']
    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields + bundle_fields),
        name='inputnode',
    )
    outputnode = pe.Node(niu.IdentityInterface(fields=['bundle_shape_tsv']), name='outputnode')
    measure = pe.Node(BundleShape(), name='measure')
    workflow.connect([
        (inputnode, measure, [(field, field) for field in bundle_fields]),
        (measure, outputnode, [('out_file', 'bundle_shape_tsv')]),
    ])  # fmt:skip

    if qsirecon_suffix:
        ds_bundle_shape = pe.Node(
            DerivativesDataSink(
                suffix='bundlestats',
                desc=remove_non_alphanumeric(name),
                extension='.tsv',
            ),
            name='ds_bundle_shape',
            run_without_submitting=True,
        )
        workflow.connect([
            (measure, ds_bundle_shape, [('out_file', 'in_file'), ('metadata', 'meta_dict')]),
        ])  # fmt:skip
        return clean_datasinks(workflow, qsirecon_suffix)
    return workflow
