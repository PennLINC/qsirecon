"""
TORTOISE recon workflows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

"""

import logging
from pathlib import Path

import nibabel as nb
import nipype.interfaces.utility as niu
import nipype.pipeline.engine as pe
from nibabel.filebasedimages import ImageFileError
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from qsirecon.interfaces.tortoise import (
    ComputeADMap,
    ComputeDECMap,
    ComputeEigVecImage,
    ComputeFAMap,
    ComputeLIMap,
    ComputeMAPMRI_NG,
    ComputeMAPMRI_PA,
    ComputeMAPMRI_RTOP,
    ComputeMDMap,
    ComputeRDMap,
    EstimateMAPMRI,
    EstimateTensor,
    TORTOISEConvert,
    check_restore_noise_map,
)

from ... import config
from ...interfaces.bids import DerivativesDataSink
from ...interfaces.ingress import find_qsiprep_noise_map
from ...interfaces.interchange import recon_workflow_input_fields
from ...interfaces.recon_scalars import TORTOISEReconScalars
from ...interfaces.reports import ScalarReport
from ...utils.bids import clean_datasinks
from ...utils.boilerplate import build_documentation
from .utils import init_scalar_output_wf

LOGGER = logging.getLogger('nipype.interface')

CITATIONS = {
    'dhollander': '(@dhollander2019response, @dhollander2016unsupervised)',
    'msmt_5tt': '(@msmt5tt)',
    'csd': '(@originalcsd, @tournier2007robust)',
    'msmt_csd': '(@originalcsd, @msmt5tt)',
}


def init_tortoise_estimator_wf(inputs_dict, name='tortoise_recon', qsirecon_suffix='', params={}):
    """Run estimators from TORTOISE.

    This workflow may run ``EstimateTensor`` and/or ``EstimateMAPMRI``
    depending on the configuration.


    Inputs

        *Default qsirecon inputs*

    Outputs



    Params

        estimate_tensor: dict
            parameters for estimating a tensor fit. A minimal example would be
            ``{"bval_cutoff": 2400, "reg_mode": "WLLS"}``.
            ``"RESTORE"`` requires a matching QSIPrep noise standard deviation map.
        estimate_mapmri: dict
            parameters for EstimateMAMPRI. A minimal example would be
            ``{"map_order": 4}``.
        estimate_tensor_separately: bool
            If you're estimating MAPMRI, should the tensor estimation occur
            first outside of the call to ``EstimateMAPMRI``? Setting to
            ``True`` would require entries for both ``"estimate_tensor"``
            and ``"estimate_mapmri"``.

    Workflow Graph
        .. workflow::
            :graph2use: orig

            from pathlib import Path
            from unittest.mock import patch
            from qsirecon import config
            from qsirecon.workflows.recon.tortoise import init_tortoise_estimator_wf

            with (
                patch.object(config.nipype, 'omp_nthreads', 1),
                patch.object(config.execution, 'output_dir', Path('.')),
            ):
                wf = init_tortoise_estimator_wf(
                    {}, params={'estimate_tensor': {'reg_mode': 'RESTORE'}}
                )
    """
    workflow = Workflow(name=name)
    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    workflow.__desc__ = (
        f'\n\n#### TORTOISE Reconstruction{suffix_str}\n\n'
        'Methods implemented in TORTOISE v4 [@tortoisev4] were used for reconstruction. '
    )

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                # Tensor fit and derivatives
                'dt_image',
                'dec_image',
                'fa_image',
                'ad_image',
                'eigvec_image',
                'eval_image',
                'gm_odf',
                'gm_txt',
                'csf_odf',
                'csf_txt',
                'scalar_image_info',
                'recon_scalars',
            ]
        ),
        name='outputnode',
    )

    recon_scalars = pe.Node(
        TORTOISEReconScalars(qsirecon_suffix=qsirecon_suffix),
        name='recon_scalars',
    )
    omp_nthreads = config.nipype.omp_nthreads

    tensor_opts = params.get('estimate_tensor', {}).copy()
    restore = tensor_opts.get('reg_mode') == 'RESTORE'
    estimate_tensor_separately = params.get('estimate_tensor_separately', False)
    if estimate_tensor_separately and not tensor_opts:
        raise Exception(
            'Setting "estimate_tensor_separately": true requires options'
            'for "estimate_tensor". Please update your pipeline config.'
        )

    # Do we have deltas?
    deltas = (params.get('big_delta', None), params.get('small_delta', None))
    approximate_deltas = None in deltas
    dwi_metadata = inputs_dict.get('dwi_metadata', {})
    if approximate_deltas:
        deltas = (
            dwi_metadata.get('LargeDelta', None),
            dwi_metadata.get('SmallDelta', None),
        )
        approximate_deltas = None in deltas

    # TORTOISE requires unzipped float32 nifti files and a bmtxt file.
    tortoise_convert = pe.Node(TORTOISEConvert(prepare_restore=restore), name='tortoise_convert')
    workflow.connect([
        (inputnode, tortoise_convert, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
            ('dwi_mask', 'mask_file'),
        ]),
    ])  # fmt:skip

    # EstimateTensor
    if tensor_opts:
        tensor_opts['num_threads'] = omp_nthreads
        estimate_tensor = pe.Node(
            EstimateTensor(**tensor_opts), name='estimate_tensor', n_procs=omp_nthreads
        )
        save_chisq = restore and bool(qsirecon_suffix) and estimate_tensor.inputs.write_cs

        # Model description
        workflow.__desc__ += 'A diffusion tensor model was fit using ``EstimateTensor``. '
        workflow.__desc__ += build_documentation(estimate_tensor) + ' '
        if restore:
            dwi_file = inputs_dict.get('dwi_file')
            if dwi_file and Path(dwi_file).is_file():
                try:
                    noise_files = find_qsiprep_noise_map(dwi_file, reject_ambiguous=True)
                    check_restore_noise_map(dwi_file, nb.load(dwi_file), **noise_files)
                except (OSError, ValueError, ImageFileError) as exc:
                    LOGGER.warning('RESTORE input check for %s: %s', dwi_file, exc)

            workflow.__desc__ += (
                'RESTORE used robust nonlinear least squares with outlier rejection '
                '[@chang2005restore]. Voxelwise noise standard deviations were taken from '
                'the QSIPrep denoiser noise map on the preprocessed DWI grid '
                '[@cieslak2021qsiprep]. '
            )
            if save_chisq:
                workflow.__desc__ += 'The RESTORE chi-squared image was saved as a derivative. '

            workflow.connect([
                (inputnode, tortoise_convert, [
                    ('noise_map', 'noise_map'),
                    ('noise_map_json', 'noise_map_json'),
                ]),
                (tortoise_convert, estimate_tensor, [('noise_file', 'noise_file')]),
            ])  # fmt:skip

        # Set up datasinks
        compute_dt_fa = pe.Node(ComputeFAMap(), name='compute_dt_fa')
        workflow.__desc__ += build_documentation(compute_dt_fa) + ' '
        compute_dt_rd = pe.Node(ComputeRDMap(), name='compute_dt_rd')
        workflow.__desc__ += build_documentation(compute_dt_rd) + ' '
        compute_dt_ad = pe.Node(ComputeADMap(), name='compute_dt_ad')
        workflow.__desc__ += build_documentation(compute_dt_ad) + ' '
        compute_dt_li = pe.Node(ComputeLIMap(), name='compute_dt_li')
        workflow.__desc__ += build_documentation(compute_dt_li) + ' '
        compute_dt_dec = pe.Node(ComputeDECMap(), name='compute_dt_dec')
        compute_dt_eigvec = pe.Node(ComputeEigVecImage(), name='compute_dt_eigvec')
        compute_md = pe.Node(ComputeMDMap(), name='compute_md')
        workflow.__desc__ += (
            '\n\nTORTOISE does not compute a mean diffusivity. '
            'Therefore, mean diffusivity was separately computed from the axial diffusivity and '
            'radial diffusivity using custom Python code. '
        )
        workflow.connect([
            (tortoise_convert, estimate_tensor, [
                ('dwi_file', 'in_file'),
                ('mask_file', 'mask'),
                ('bmtxt_file', 'bmtxt_file')]),
            (estimate_tensor, compute_dt_fa, [
                ('dt_file', 'in_file'),
                ('am_file', 'am_file')]),
            (estimate_tensor, compute_dt_rd, [
                ('dt_file', 'in_file'),
                ('am_file', 'am_file')]),
            (estimate_tensor, compute_dt_ad, [
                ('dt_file', 'in_file'),
                ('am_file', 'am_file')]),
            (estimate_tensor, compute_dt_li, [
                ('dt_file', 'in_file'),
                ('am_file', 'am_file')]),
            (estimate_tensor, compute_dt_dec, [
                ('dt_file', 'in_file'),
                ('am_file', 'am_file')]),
            (estimate_tensor, compute_dt_eigvec, [
                ('dt_file', 'in_file')]),
            (estimate_tensor, outputnode, [('dt_file', 'dt_image')]),
            (compute_dt_dec, outputnode, [('dec_file', 'dec_image')]),
            (compute_dt_eigvec, outputnode, [
                ('evec_file', 'eigvec_image'),
                ('eval_file', 'eval_image'),
            ]),
            (estimate_tensor, recon_scalars, [('am_file', 'am_file')]),
            (compute_dt_fa, recon_scalars, [('fa_file', 'fa_file')]),
            (compute_dt_rd, recon_scalars, [('rd_file', 'rd_file')]),
            (compute_dt_ad, recon_scalars, [('ad_file', 'ad_file')]),
            (compute_dt_li, recon_scalars, [('li_file', 'li_file')]),
            (compute_dt_ad, compute_md, [('ad_file', 'ad')]),
            (compute_dt_rd, compute_md, [('rd_file', 'rd')]),
            (compute_md, recon_scalars, [
                ('md', 'md'),
                ('md_metadata', 'md_metadata'),
            ]),
        ])  # fmt:skip

    mapmri_opts = params.get('estimate_mapmri', {})
    if tensor_opts and mapmri_opts:
        # Split up the sections
        workflow.__desc__ += '\n\n'

    if mapmri_opts:
        # MAPMRI-only steps
        # Set deltas if we have them. Prevent only one from being defined
        if approximate_deltas:
            LOGGER.warning('Both "big_delta" and "small_delta" are required for precise MAPMRI')
        else:
            mapmri_opts['big_delta'], mapmri_opts['small_delta'] = deltas

        mapmri_opts['num_threads'] = omp_nthreads

        estimate_mapmri = pe.Node(
            EstimateMAPMRI(**mapmri_opts),
            name='estimate_mapmri',
            n_procs=omp_nthreads,
        )

        compute_mapmri_pa = pe.Node(
            ComputeMAPMRI_PA(num_threads=1),
            name='compute_mapmri_pa',
            n_procs=1,
        )

        compute_mapmri_rtop = pe.Node(
            ComputeMAPMRI_RTOP(num_threads=1),
            name='compute_mapmri_rtop',
            n_procs=1,
        )

        compute_mapmri_ng = pe.Node(
            ComputeMAPMRI_NG(num_threads=1),
            name='compute_mapmri_ng',
            n_procs=1,
        )

        if estimate_tensor_separately:
            workflow.connect([
                (estimate_tensor, estimate_mapmri, [
                    ('dt_file', 'dt_file'),
                    ('am_file', 'a0_file'),
                ]),
            ])  # fmt:skip

        workflow.connect([
            (tortoise_convert, estimate_mapmri, [
                ('bmtxt_file', 'bmtxt_file'),
                ('dwi_file', 'in_file'),
                ('mask_file', 'mask'),
            ]),
            (estimate_mapmri, compute_mapmri_pa, [
                ('coeffs_file', 'in_file'),
                ('uvec_file', 'uvec_file'),
            ]),
            (compute_mapmri_pa, recon_scalars, [
                ('pa_file', 'pa_file'),
                ('path_file', 'path_file'),
            ]),
            (estimate_mapmri, compute_mapmri_rtop, [
                ('coeffs_file', 'in_file'),
                ('uvec_file', 'uvec_file'),
            ]),
            (compute_mapmri_rtop, recon_scalars, [
                ('rtop_file', 'rtop_file'),
                ('rtap_file', 'rtap_file'),
                ('rtpp_file', 'rtpp_file'),
            ]),
            (estimate_mapmri, compute_mapmri_ng, [
                ('coeffs_file', 'in_file'),
                ('uvec_file', 'uvec_file'),
            ]),
            (compute_mapmri_ng, recon_scalars, [
                ('ng_file', 'ng_file'),
                ('ngpar_file', 'ngpar_file'),
                ('ngperp_file', 'ngperp_file'),
            ]),
        ])  # fmt:skip

    if qsirecon_suffix:
        if tensor_opts:
            # Non-scalar tensor outputs (4D / RGB) are saved directly via
            # DerivativesDataSink so they are excluded from recon_scalars,
            # ScalarReport, and downstream scalar mapping (bundles/atlases/templates).
            tensor_datasinks = [
                (
                    'dt_tensor',
                    estimate_tensor,
                    'dt_file',
                    'tensor',
                    'Diffusion tensor (6 components: Dxx, Dyy, Dzz, Dxy, Dxz, Dyz) '
                    'from a TORTOISE tensor fit',
                ),
                (
                    'dt_dec',
                    compute_dt_dec,
                    'dec_file',
                    'dec',
                    'Directionally encoded color (DEC) map from a TORTOISE tensor fit',
                ),
                (
                    'dt_evec',
                    compute_dt_eigvec,
                    'evec_file',
                    'evec',
                    'Diffusion tensor eigenvectors (9 volumes: e1, e2, e3) '
                    'from a TORTOISE tensor fit',
                ),
                (
                    'dt_eval',
                    compute_dt_eigvec,
                    'eval_file',
                    'eval',
                    'Diffusion tensor eigenvalues (3 volumes) from a TORTOISE tensor fit',
                ),
            ]
            if save_chisq:
                tensor_datasinks.append(
                    (
                        'dt_chisq',
                        estimate_tensor,
                        'cs_file',
                        'chisq',
                        'Chi-squared goodness of fit from a TORTOISE RESTORE tensor fit',
                    )
                )

            for ds_suffix, src_node, src_field, param, desc in tensor_datasinks:
                ds_node = pe.Node(
                    DerivativesDataSink(
                        dismiss_entities=['desc'],
                        datatype='dwi',
                        suffix='dwimap',
                        extension='nii.gz',
                        compress=True,
                        model='tensor',
                        param=param,
                        meta_dict={'Description': desc},
                    ),
                    name=f'ds_{ds_suffix}',
                    run_without_submitting=True,
                )
                workflow.connect([(src_node, ds_node, [(src_field, 'in_file')])])

        scalar_output_wf = init_scalar_output_wf()
        workflow.connect([
            (inputnode, scalar_output_wf, [('dwi_file', 'inputnode.source_file')]),
            (recon_scalars, scalar_output_wf, [('scalar_info', 'inputnode.scalar_configs')]),
        ])  # fmt:skip

        plot_scalars = pe.Node(
            ScalarReport(),
            name='plot_scalars',
            n_procs=omp_nthreads,
        )
        workflow.connect([
            (inputnode, plot_scalars, [
                ('acpc_preproc', 'underlay'),
                ('acpc_seg', 'dseg'),
                ('dwi_mask', 'mask_file'),
            ]),
            (recon_scalars, plot_scalars, [('scalar_info', 'scalar_metadata')]),
            (scalar_output_wf, plot_scalars, [('outputnode.scalar_files', 'scalar_maps')]),
            (scalar_output_wf, outputnode, [('outputnode.scalar_configs', 'recon_scalars')]),
        ])  # fmt:skip

        ds_report_scalars = pe.Node(
            DerivativesDataSink(
                datatype='figures',
                desc='scalars',
                suffix='dwimap',
                dismiss_entities=['dsistudiotemplate'],
            ),
            name='ds_report_scalars',
            run_without_submitting=True,
        )
        workflow.connect([(plot_scalars, ds_report_scalars, [('out_report', 'in_file')])])
    else:
        # If not writing out scalar files, pass the working directory scalar configs
        workflow.connect([(recon_scalars, outputnode, [('scalar_info', 'recon_scalars')])])

    return clean_datasinks(workflow, qsirecon_suffix)
