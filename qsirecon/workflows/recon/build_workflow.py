"""This module contains the functions that build the nipype workflows from the workflow specs."""

from copy import deepcopy
from pprint import pformat

import nipype.pipeline.engine as pe
from nipype.interfaces import utility as niu
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces.interchange import default_input_set, recon_workflow_input_fields
from ...interfaces.qc_maps import DEFAULT_QC_MAPS, find_qsiprep_qc_maps, usable_qc_maps
from .amico import init_amico_noddi_fit_wf
from .bundle_shape import init_bundle_shape_wf
from .converters import init_fod_fib_wf, init_mif_to_fibgz_wf, init_qsirecon_to_fsl_wf
from .dipy import (
    init_dipy_brainsuite_shore_recon_wf,
    init_dipy_dki_recon_wf,
    init_dipy_force_recon_wf,
    init_dipy_mapmri_recon_wf,
)
from .dsi_studio import (
    init_dsi_studio_autotrack_registration_wf,
    init_dsi_studio_autotrack_wf,
    init_dsi_studio_connectivity_wf,
    init_dsi_studio_export_wf,
    init_dsi_studio_recon_wf,
    init_dsi_studio_tractography_wf,
)
from .mrtrix import (
    init_global_tractography_wf,
    init_mrtrix_connectivity_wf,
    init_mrtrix_csd_recon_wf,
    init_mrtrix_tractography_wf,
)
from .qc_scalars import init_qsiprep_qc_scalars_wf
from .rsi import init_rsi_fit_wf
from .scalar_mapping import (
    init_scalar_to_atlas_wf,
    init_scalar_to_bundle_wf,
    init_scalar_to_template_wf,
)
from .steinhardt import init_steinhardt_order_param_wf
from .tortoise import init_tortoise_estimator_wf
from .utils import (
    init_conform_dwi_wf,
    init_discard_repeated_samples_wf,
    init_gradient_select_wf,
    init_test_wf,
)


def _check_repeats(nodelist):
    total_len = len(nodelist)
    unique_len = len(set(nodelist))
    if not total_len == unique_len:
        raise Exception


def _check_tractseg_inputs(workflow_spec):
    """Make sure every TractSeg node gets white matter FODs from an MRtrix3 csd node.

    Other upstream nodes, and csd nodes that only estimate response functions,
    never fill in ``fod_sh_mif``, so the TractSeg node would fail mid-run.
    """
    nodes = {node_spec.get('name'): node_spec for node_spec in workflow_spec['nodes']}
    for node_spec in workflow_spec['nodes']:
        if node_spec.get('software') != 'TractSeg':
            continue

        upstream = nodes.get(node_spec.get('input', 'qsirecon'))
        if (
            upstream is None
            or upstream.get('software') != 'MRTrix3'
            or upstream.get('action') != 'csd'
            or not upstream.get('parameters', {}).get('fod')
        ):
            raise ValueError(
                f'TractSeg node "{node_spec.get("name")}" needs white matter FODs, so its '
                '"input" must be an MRtrix3 "csd" node with "fod" parameters.'
            )


def _check_bundle_map_input(workflow, node_spec):
    """Raise an error if a bundle_map node's input does not provide streamlines for each bundle.

    Nodes are connected by matching field names, so without this check the mapper would get
    no bundles and write empty tables.
    """
    input_name = node_spec.get('input', 'qsirecon')
    provided = set()
    if input_name != 'qsirecon':
        provided = set(workflow.get_node(f'{input_name}.outputnode').outputs.get())

    missing = sorted({'tck_files', 'bundle_names'} - provided)
    if missing:
        raise ValueError(
            f'Node {node_spec["name"]} (action "bundle_map") maps scalars to the streamlines of '
            f'each bundle, but its input, {input_name}, does not provide {" or ".join(missing)}. '
            'Use a node that writes streamlines for each bundle, such as DSI Studio autotrack. '
            'MPAT computes density maps instead of streamlines, so it is not supported.'
        )


def _inherit_bundle_shape_suffix(nodes):
    """Write bundle shape derivatives to the tractography node's derivative dataset."""
    specs = {node['name']: node for node in nodes if 'name' in node}
    for node in nodes:
        if node.get('action') != 'bundle_shape':
            continue
        upstream = specs.get(node.get('input'))
        if upstream is None:
            raise ValueError(
                f'Bundle shape node {node["name"]!r} needs the name of a bundle tractography '
                'node as its "input".'
            )
        suffix = upstream.get('qsirecon_suffix')
        if not suffix or node.get('qsirecon_suffix', suffix) != suffix:
            raise ValueError(
                f'Bundle shape node {node["name"]!r} must use the same non-empty '
                '"qsirecon_suffix" as its bundle tractography input node.'
            )
        node['qsirecon_suffix'] = suffix


def _check_bundle_shape_input(workflow, node_spec, upstream_spec):
    """Check for bundle streamlines and request the segmented tractogram from pyAFQ."""
    input_name = upstream_spec['name']
    fields = workflow.get_node(f'{input_name}.outputnode').outputs.get()
    if 'bundle_tractogram' in fields:
        workflow.get_node(f'{input_name}.run_afq').inputs.export_bundle_tractogram = True
        return

    if {'tck_files', 'bundle_names'} <= fields.keys() and (
        upstream_spec.get('software') != 'TractSeg'
        or f'{input_name}.run_tracking' in workflow.list_node_names()
    ):
        return
    raise ValueError(
        f'Bundle shape node {node_spec["name"]!r} needs per-bundle streamlines from its '
        f'input {input_name!r}. Use pyAFQ, DSI Studio autotrack, or TractSeg with tracking '
        'enabled.'
    )


def init_dwi_recon_workflow(
    workflow_spec,
    inputs_dict,
    name='recon_wf',
):
    """Convert a workflow spec into a nipype workflow.

    Parameters
    ----------
    workflow_spec : dict
        A dictionary that describes the workflow to be built.
    inputs_dict : dict
        A dictionary of inputs to the workflow.
        Keys include "dwi_file" (path to the DWI file),
        "dwi_metadata" (metadata for the DWI file),
        and the keys from the ``status`` output of
        :func:`~qsirecon.workflows.recon.anatomical.init_dwi_recon_anatomical_workflow`.
    """

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields), name='inputnode'
    )
    # We don't want to modify the original workflow spec
    workflow_spec = deepcopy(workflow_spec)
    if 'dwi_file' in inputs_dict:
        workflow_spec = _drop_unavailable_qc_nodes(workflow_spec, inputs_dict['dwi_file'])

    _check_tractseg_inputs(workflow_spec)
    _inherit_bundle_shape_suffix(workflow_spec['nodes'])
    # Read nodes from workflow spec, make sure we can implement them
    nodes_to_add = []
    workflow_metadata_nodes = {}
    for node_spec in workflow_spec['nodes']:
        if not node_spec.get('name'):
            raise Exception(f'Node has no name [{node_spec}]')

        new_node = workflow_from_spec(
            inputs_dict=inputs_dict,
            node_spec=node_spec,
        )
        if new_node is None:
            raise Exception(f'Unable to create a node for {node_spec}')

        nodes_to_add.append(new_node)

        # Make an identity interface that just has the info of this node
        workflow_metadata_nodes[node_spec['name']] = pe.Node(
            niu.IdentityInterface(fields=['input_metadata']),
            name=f'{node_spec["name"]}_spec',
        )
        workflow_metadata_nodes[node_spec['name']].inputs.input_metadata = node_spec
        nodes_to_add.append(workflow_metadata_nodes[node_spec['name']])

    workflow.add_nodes(nodes_to_add)
    _check_repeats(workflow.list_node_names())

    # Now that all nodes are in the workflow, connect them
    for node_spec in workflow_spec['nodes']:
        # get the nipype node object
        node_name = node_spec['name']
        node = workflow.get_node(node_name)

        # If this node is consuming scalar images from other nodes, add them to the input.
        # We can't collect scalars from this node or it would create a cycle in the graph.
        scalar_source = node_spec.get('scalars_from', None)
        if scalar_source:
            found = False
            for in_node_spec in workflow_spec['nodes']:
                if in_node_spec['name'] == scalar_source:
                    in_node = workflow.get_node(in_node_spec['name'])
                    workflow.connect([
                        (in_node, node, [
                            ('outputnode.recon_scalars', 'inputnode.collected_scalars'),
                        ]),
                    ])  # fmt:skip
                    found = True

            if not found:
                raise ValueError(
                    f'Node {node_name} requires scalars from {scalar_source}, '
                    f'but {scalar_source} is not in the workflow'
                )

        if node_spec['action'] == 'bundle_map':
            _check_bundle_map_input(workflow, node_spec)
        elif node_spec['action'] == 'bundle_shape':
            upstream_spec = workflow_metadata_nodes[node_spec['input']].inputs.input_metadata
            _check_bundle_shape_input(workflow, node_spec, upstream_spec)

        # If there is no input specified OR if "qsirecon", there are no upstream nodes
        if node_spec.get('input', 'qsirecon') == 'qsirecon':
            # directly connect all the qsirecon outputs to every node
            workflow.connect([
                (
                    inputnode,
                    node,
                    _as_connections(recon_workflow_input_fields, dest_prefix='inputnode.'),
                ),
            ])  # fmt:skip

        # connect the outputs from the upstream node to this node
        else:
            upstream_node = workflow.get_node(node_spec['input'])
            upstream_outputnode_name = node_spec['input'] + '.outputnode'
            upstream_outputnode = workflow.get_node(upstream_outputnode_name)
            upstream_outputs = set(upstream_outputnode.outputs.get().keys())
            downstream_inputnode_name = node_name + '.inputnode'
            downstream_inputnode = workflow.get_node(downstream_inputnode_name)
            downstream_inputs = set(downstream_inputnode.outputs.get().keys())

            connect_from_upstream = upstream_outputs.intersection(downstream_inputs)
            connect_from_qsirecon = default_input_set - connect_from_upstream

            config.loggers.workflow.debug(
                'connecting %s from %s to %s', connect_from_qsirecon, inputnode, node
            )
            workflow.connect([
                (
                    inputnode,
                    node,
                    _as_connections(
                        connect_from_qsirecon - {'mapping_metadata'},
                        dest_prefix='inputnode.',
                    ),
                ),
            ])  # fmt:skip
            _check_repeats(workflow.list_node_names())

            config.loggers.workflow.debug(
                'connecting %s from %s to %s',
                connect_from_upstream,
                upstream_outputnode_name,
                downstream_inputnode_name,
            )
            workflow.connect([
                (
                    upstream_node,
                    node,
                    _as_connections(
                        connect_from_upstream - {'mapping_metadata'},
                        src_prefix='outputnode.',
                        dest_prefix='inputnode.',
                    ),
                )
            ])  # fmt:skip
            _check_repeats(workflow.list_node_names())

            # Send metadata about the upstream node into the downstream node
            workflow.connect(
                workflow_metadata_nodes[node_spec['input']],
                'input_metadata',
                node,
                'inputnode.mapping_metadata')  # fmt:skip

        # There are some special cases where we need a second input node.
        if 'csd_input' in node_spec:
            csd_input = node_spec['csd_input']
            config.loggers.workflow.info(f'Using csd inputs from {csd_input} in {node_name}.')

            special_upstream_node = workflow.get_node(csd_input)
            special_upstream_outputnode_name = f'{csd_input}.outputnode'
            special_upstream_outputnode = workflow.get_node(special_upstream_outputnode_name)
            special_upstream_outputs = set(special_upstream_outputnode.outputs.get().keys())

            downstream_inputnode_name = f'{node_name}.inputnode'
            downstream_inputnode = workflow.get_node(downstream_inputnode_name)
            downstream_inputs = set(downstream_inputnode.outputs.get().keys())

            connect_from_special_upstream = special_upstream_outputs.intersection(
                downstream_inputs
            )
            config.loggers.workflow.info(
                'connecting %s from %s to %s',
                connect_from_special_upstream,
                special_upstream_node,
                node,
            )
            workflow.connect([
                (
                    special_upstream_node,
                    node,
                    _as_connections(
                        connect_from_special_upstream - {'mapping_metadata'},
                        src_prefix='outputnode.',
                        dest_prefix='inputnode.',
                    ),
                ),
            ])  # fmt:skip
            _check_repeats(workflow.list_node_names())

    # Set the source_file for any datasinks
    for node in workflow.list_node_names():
        node_name = node.split('.')[-1]
        if node_name.startswith(('ds_', 'recon_scalars')):
            workflow.connect([
                (inputnode, workflow.get_node(node), [('dwi_file', 'source_file')]),
            ])  # fmt:skip

    return workflow


def workflow_from_spec(inputs_dict, node_spec):
    """Build a nipype workflow based on a json file."""
    software = node_spec.get('software', 'qsirecon')
    qsirecon_suffix = node_spec.get('qsirecon_suffix', '')
    node_name = node_spec.get('name', None)
    parameters = node_spec.get('parameters', {})

    # It makes more sense intuitively to have scalars_from in the
    # root of a recon spec "node". But to pass it to the workflow
    # it needs to go in parameters
    if node_spec.get('scalars_from'):
        if parameters.get('scalars_from'):
            config.loggers.workflow.warning('overwriting scalars_from in parameters')
        parameters['scalars_from'] = node_spec['scalars_from']

    if node_name is None:
        raise Exception(f'Node {node_spec} must have a "name" attribute')
    kwargs = {
        'inputs_dict': inputs_dict,
        'name': node_name,
        'qsirecon_suffix': qsirecon_suffix,
        'params': parameters,
    }
    if node_spec['action'] == 'connectivity' and not config.execution.atlases:
        raise ValueError(
            'Connectivity estimation requires atlases. '
            'Please set the `--atlases` flag in your qsirecon command.'
        )

    # DSI Studio operations
    if software == 'DSI Studio':
        if node_spec['action'] == 'reconstruction':
            return init_dsi_studio_recon_wf(**kwargs)
        if node_spec['action'] == 'export':
            return init_dsi_studio_export_wf(**kwargs)
        if node_spec['action'] == 'tractography':
            return init_dsi_studio_tractography_wf(**kwargs)
        if node_spec['action'] == 'connectivity':
            return init_dsi_studio_connectivity_wf(**kwargs)
        if node_spec['action'] == 'autotrack_registration':
            return init_dsi_studio_autotrack_registration_wf(**kwargs)
        if node_spec['action'] == 'autotrack':
            return init_dsi_studio_autotrack_wf(**kwargs)

    # MRTrix3 operations
    elif software == 'MRTrix3':
        if node_spec['action'] == 'csd':
            return init_mrtrix_csd_recon_wf(**kwargs)
        if node_spec['action'] == 'global_tractography':
            return init_global_tractography_wf(**kwargs)
        if node_spec['action'] == 'tractography':
            return init_mrtrix_tractography_wf(**kwargs)
        if node_spec['action'] == 'connectivity':
            return init_mrtrix_connectivity_wf(**kwargs)

    # Dipy operations
    elif software == 'Dipy':
        if node_spec['action'] == '3dSHORE_reconstruction':
            return init_dipy_brainsuite_shore_recon_wf(**kwargs)
        if node_spec['action'] == 'MAPMRI_reconstruction':
            return init_dipy_mapmri_recon_wf(**kwargs)
        if node_spec['action'] == 'DKI_reconstruction':
            return init_dipy_dki_recon_wf(**kwargs)
        if node_spec['action'] == 'FORCE_reconstruction':
            return init_dipy_force_recon_wf(**kwargs)

    # AMICO operations
    elif software == 'AMICO':
        if node_spec['action'] == 'fit_noddi':
            return init_amico_noddi_fit_wf(**kwargs)

    # ABCD Study RSI operations
    elif software == 'RSI':
        if node_spec['action'] == 'fit_rsi':
            return init_rsi_fit_wf(**kwargs)

    elif software == 'pyAFQ':
        from .pyafq import init_pyafq_wf

        if node_spec['action'] == 'pyafq_tractometry':
            return init_pyafq_wf(**kwargs)

    elif software == 'MPAT':
        from .mpat import init_mpat_wf

        if node_spec['action'] == 'tractography':
            return init_mpat_wf(**kwargs)

    elif software == 'TORTOISE':
        if node_spec['action'] == 'estimate':
            return init_tortoise_estimator_wf(**kwargs)

    elif software == 'TractSeg':
        if node_spec['action'] == 'tract_segmentation':
            from .tractseg import init_tractseg_wf

            return init_tractseg_wf(**kwargs)

    # qsirecon operations
    else:
        if node_spec['action'] == 'discard_repeated_samples':
            return init_discard_repeated_samples_wf(**kwargs)
        if node_spec['action'] == 'select_gradients':
            return init_gradient_select_wf(**kwargs)
        if node_spec['action'] == 'conform':
            return init_conform_dwi_wf(**kwargs)
        if node_spec['action'] == 'mif_to_fib':
            return init_mif_to_fibgz_wf(**kwargs)
        if node_spec['action'] == 'reorient_fslstd':
            return init_qsirecon_to_fsl_wf(**kwargs)
        if node_spec['action'] == 'steinhardt_order_parameters':
            return init_steinhardt_order_param_wf(**kwargs)
        if node_spec['action'] == 'bundle_map':
            return init_scalar_to_bundle_wf(**kwargs)
        if node_spec['action'] == 'bundle_shape':
            return init_bundle_shape_wf(**kwargs)
        if node_spec['action'] == 'template_map':
            return init_scalar_to_template_wf(**kwargs)
        if node_spec['action'] == 'test_workflow':
            return init_test_wf(**kwargs)
        if node_spec['action'] == 'fod_fib_merge':
            return init_fod_fib_wf(**kwargs)
        if node_spec['action'] == 'parcellate_scalars':
            return init_scalar_to_atlas_wf(**kwargs)
        if node_spec['action'] == 'qsiprep_qc_scalars':
            return init_qsiprep_qc_scalars_wf(**kwargs)

    raise Exception(f'Unknown node {pformat(node_spec)}')


def _drop_unavailable_qc_nodes(workflow_spec, dwi_file):
    """Remove ``qsiprep_qc_scalars`` nodes that have no QC maps to use.

    Older QSIPrep versions wrote none of these maps.
    Rather than failing, the node is dropped for this DWI,
    along with every node that takes scalars or inputs from it.
    """
    qc_maps = find_qsiprep_qc_maps(dwi_file)
    dropped = set()
    for node_spec in workflow_spec['nodes']:
        if node_spec.get('action') != 'qsiprep_qc_scalars':
            continue
        include = node_spec.get('parameters', {}).get('include', DEFAULT_QC_MAPS)
        if not usable_qc_maps(qc_maps, include):
            config.loggers.workflow.warning(
                f'Skipping {node_spec["name"]}: QSIPrep wrote none of the QC maps it uses '
                f'({", ".join(include)}) for {dwi_file}'
            )
            dropped.add(node_spec['name'])

    if not dropped:
        return workflow_spec

    kept = []
    for node_spec in workflow_spec['nodes']:
        if node_spec['name'] in dropped:
            continue

        scalars_from = node_spec.get('scalars_from')
        if isinstance(scalars_from, list):
            remaining = [src for src in scalars_from if src not in dropped]
            lost_all_sources = bool(scalars_from) and not remaining
            node_spec['scalars_from'] = remaining
        else:
            lost_all_sources = scalars_from in dropped

        if lost_all_sources or node_spec.get('input') in dropped:
            config.loggers.workflow.warning(
                f'Skipping {node_spec["name"]}: it depends on a skipped QSIPrep QC node'
            )
            dropped.add(node_spec['name'])
            continue
        kept.append(node_spec)

    workflow_spec['nodes'] = kept
    return workflow_spec


def _as_connections(attr_list, src_prefix='', dest_prefix=''):
    return [(src_prefix + item, dest_prefix + item) for item in attr_list]
