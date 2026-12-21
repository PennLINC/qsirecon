"""
Miscellaneous workflows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

"""

import nipype.interfaces.utility as niu
import nipype.pipeline.engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ...interfaces import ConformDwi
from ...interfaces.bids import GRID_ENTITIES, DerivativesDataSink
from ...interfaces.gradients import GradientSelect, RemoveDuplicates
from ...interfaces.interchange import recon_workflow_input_fields
from ...interfaces.mrtrix import MRTrixGradientTable
from ...interfaces.recon_scalars import DisorganizeScalarData, OrganizeScalarData
from ...interfaces.utils import TestReportPlot, WriteSidecar
from ...utils.bids import clean_datasinks


def connect_anat_underlay(workflow, inputnode, plot_node, inputs_dict):
    """Show the anatomical image behind a ReconPeaksReport's peaks and ODFs, if there is one.

    ``acpc_preproc`` (the T1w or T2w) and ``acpc_brain_mask`` are in the same AC-PC world
    space as the DWIs, so TRXViz can draw them behind the glyphs at full resolution.
    """
    if not inputs_dict.get('has_qsiprep_anat'):
        return

    workflow.connect([
        (inputnode, plot_node, [
            ('acpc_preproc', 'anat_file'),
            ('acpc_brain_mask', 'anat_mask_file'),
        ]),
    ])  # fmt:skip


def init_conform_dwi_wf(inputs_dict, name='conform_dwi', qsirecon_suffix='', params={}):
    """If data were preprocessed elsewhere, ensure the gradients and images
    conform to LPS+ before running other parts of the pipeline."""
    workflow = Workflow(name=name)
    workflow.__desc__ = 'The dMRI data were conformed to LPS+ orientation.'

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['dwi_file', 'bval_file', 'bvec_file', 'b_file']),
        name='outputnode',
    )

    conform = pe.Node(ConformDwi(), name='conform_dwi')
    grad_table = pe.Node(MRTrixGradientTable(), name='grad_table')
    workflow.connect([
        (inputnode, conform, [
            ('dwi_file', 'dwi_file')]),
        (conform, grad_table, [
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file')]),
        (grad_table, outputnode, [
            ('gradient_file', 'b_file')]),
        (conform, outputnode, [
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
            ('dwi_file', 'dwi_file')])
    ])  # fmt:skip
    return workflow


def init_discard_repeated_samples_wf(
    inputs_dict,
    name='discard_repeats',
    qsirecon_suffix='',
    params={},
):
    """Remove a sample if a similar direction/gradient has already been sampled."""
    workflow = Workflow(name=name)
    workflow.__desc__ = (
        'Volumes in the dMRI data were discarded if a similar direction/gradient has already been '
        'sampled. '
        'A volume was classified as a duplicate if the distance between its scaled gradient '
        f"vector and a previous volume's was less than {params.get('distance_cutoff', 5.0)} "
        's / mm^2.'
    )

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'dwi_file',
                'bval_file',
                'bvec_file',
                'local_bvec_file',
                'b_file',
                'btable_file',
            ]
        ),
        name='outputnode',
    )

    discard_repeats = pe.Node(RemoveDuplicates(**params), name='discard_repeats')
    workflow.connect([
        (inputnode, discard_repeats, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('b_file', 'b_file'),
            ('btable_file', 'btable_file'),
            ('bvec_file', 'bvec_file')]),
        (discard_repeats, outputnode, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('b_file', 'b_file'),
            ('btable_file', 'btable_file'),
            ('bvec_file', 'bvec_file')])
    ])  # fmt:skip

    return workflow


def init_gradient_select_wf(
    inputs_dict,
    name='gradient_select_wf',
    qsirecon_suffix='',
    params={},
):
    """Remove a sample if a similar direction/gradient has already been sampled."""
    workflow = Workflow(name=name)
    workflow.__desc__ = 'Gradients were selected based on the requested shells.'

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'dwi_file',
                'bval_file',
                'bvec_file',
                'local_bvec_file',
                'b_file',
                'btable_file',
            ]
        ),
        name='outputnode',
    )

    gradient_select = pe.Node(GradientSelect(**params), name='gradient_select')
    workflow.connect([
        (inputnode, gradient_select, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('b_file', 'b_file'),
            ('btable_file', 'btable_file'),
            ('bvec_file', 'bvec_file')]),
        (gradient_select, outputnode, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('b_file', 'b_file'),
            ('btable_file', 'btable_file'),
            ('bvec_file', 'bvec_file')])
    ])  # fmt:skip

    return workflow


def init_scalar_output_wf(
    name='scalar_output_wf',
    on_source_grid=True,
    res=None,
    cohort=None,
):
    """Write out reconstructed scalar maps.

    Parameters
    ----------
    name : :obj:`str`, optional
        Name of the workflow.
    on_source_grid : :obj:`bool`, optional
        Whether the scalar maps are on the grid of the source file (the preprocessed
        DWI). If so, they keep its ``res`` entity, so the maps of one DWI preprocessed at
        two resolutions get different names. If not, as for maps resampled to a
        template, the source's ``res`` is dropped and ``res`` gives theirs.
    res : :obj:`str`, optional
        Value of the ``res`` entity in the names of the files written, for scalar maps
        on a template grid whose resolution was requested with ``--output-spaces``.
        Only used when ``on_source_grid`` is False.
        By default those files have no ``res`` entity.
    cohort : :obj:`str`, optional
        Value of the ``cohort`` entity in the names of the files written, for scalar maps
        in a template space with cohorts, such as ``MNIInfant``.
        Only used when ``on_source_grid`` is False.
    """
    if on_source_grid and (res or cohort):
        raise ValueError(
            'res and cohort entities can only be set for maps resampled to a template.'
        )

    workflow = Workflow(name=name)

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'source_file',
                'scalar_configs',
                # Entities
                'space',
            ],
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['scalar_files', 'scalar_configs']),
        name='outputnode',
    )

    organize_scalar_data = pe.MapNode(
        OrganizeScalarData(),
        iterfield=['scalar_config'],
        name='organize_scalar_data',
    )
    workflow.connect([(inputnode, organize_scalar_data, [('scalar_configs', 'scalar_config')])])

    ds_scalar = pe.MapNode(
        DerivativesDataSink(
            dismiss_entities=['desc'] if on_source_grid else ['desc', *GRID_ENTITIES],
            datatype='dwi',
            suffix='dwimap',
            extension='nii.gz',
        ),
        iterfield=['in_file', 'meta_dict', 'model', 'param', 'stat', 'desc'],
        name='ds_scalar',
        run_without_submitting=True,
    )
    if res:
        ds_scalar.inputs.res = res

    if cohort:
        ds_scalar.inputs.cohort = cohort

    workflow.connect([
        (inputnode, ds_scalar, [
            ('source_file', 'source_file'),
            ('space', 'space'),
        ]),
        (organize_scalar_data, ds_scalar, [
            ('scalar_file', 'in_file'),
            ('metadata', 'meta_dict'),
            ('model', 'model'),
            ('param', 'param'),
            ('stat', 'stat'),
            ('desc', 'desc'),
        ]),
        (ds_scalar, outputnode, [('out_file', 'scalar_files')]),
    ])  # fmt:skip

    disorganize_scalar_data = pe.MapNode(
        DisorganizeScalarData(),
        iterfield=['scalar_config', 'scalar_file'],
        name='disorganize_scalar_data',
    )
    workflow.connect([
        (inputnode, disorganize_scalar_data, [('scalar_configs', 'scalar_config')]),
        (ds_scalar, disorganize_scalar_data, [('out_file', 'scalar_file')]),
        (disorganize_scalar_data, outputnode, [('scalar_config', 'scalar_configs')]),
    ])  # fmt:skip

    return workflow


def init_test_wf(inputs_dict, name='test_wf', qsirecon_suffix='test', params={}):
    """A workflow for testing how derivatives will be saved."""
    workflow = Workflow(name=name)
    workflow.__desc__ = (
        '\n\n#### Testing Workflow\n\nThis workflow tests boilerplate, figures and derivatives.'
    )

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['fibgz', 'recon_scalars']), name='outputnode'
    )
    outputnode.inputs.recon_scalars = []

    write_metadata = pe.Node(WriteSidecar(metadata=inputs_dict), name='write_metadata')
    plot_image = pe.Node(TestReportPlot(), name='plot_image')

    ds_metadata = pe.Node(
        DerivativesDataSink(desc='availablemetadata'),
        name='ds_metadata',
        run_without_submitting=True,
    )
    ds_plot = pe.Node(
        DerivativesDataSink(desc='exampleplot', datatype='figures', extension='.png'),
        name='ds_plot',
        run_without_submitting=True,
    )
    workflow.connect([
        (inputnode, plot_image, [('dwi_file', 'dwi_file')]),
        (write_metadata, ds_metadata, [('out_file', 'in_file')]),
        (plot_image, ds_plot, [('out_file', 'in_file')]),
    ])  # fmt:skip

    return clean_datasinks(workflow, qsirecon_suffix)
