"""
MRTrix workflows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Note that in nipype interfaces the threading-controlling attribute is
``nthreads``, not the typical ``num_threads`` expected by nipype.
To keep threading consistent between nipype and mrtrix, the
``nthreads`` attribute needs to be set in the interface and the
``n_procs`` attribute needs to be set on the Node.

"""

import logging
import os

import nipype.interfaces.utility as niu
import nipype.pipeline.engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces.bids import DerivativesDataSink
from ...interfaces.interchange import recon_workflow_input_fields
from ...interfaces.mrtrix import (
    SIFT2,
    EstimateFOD,
    GlobalTractography,
    MRTrixAtlasGraph,
    MRTrixIngress,
    MTNormalize,
    SS3TDwi2Response,
    SS3TEstimateFOD,
    TckGen,
)
from ...interfaces.reports import ConnectivityReport, ReconPeaksReport
from ...interfaces.utils import LoadResponseFunctions
from ...utils.bids import clean_datasinks
from ...utils.misc import remove_non_alphanumeric
from .utils import connect_anat_underlay

LOGGER = logging.getLogger('nipype.interface')
MULTI_RESPONSE_ALGORITHMS = ('dhollander', 'msmt_5tt')

CITATIONS = {
    'dhollander': '(@dhollander2019response, @dhollander2016unsupervised)',
    'msmt_5tt': '(@msmt5tt)',
    'csd': '(@originalcsd, @tournier2007robust)',
    'msmt_csd': '(@originalcsd, @msmt5tt)',
}


def init_mrtrix_csd_recon_wf(inputs_dict, name='mrtrix_recon', qsirecon_suffix='', params={}):
    """Estimate response functions and optionally compute FOD images for WM, GM and CSF.

    Two-tissue MSMT-CSD supports b=0 plus one or more diffusion-weighted shells.
    Three-tissue MSMT-CSD requires b=0 plus at least two diffusion-weighted shells.

    Inputs

        *Default qsirecon inputs*

        qsiprep_5tt_hsvs
            A hybrid surface volume segmentation 5tt image aligned with the
            QSIRecon T1w


    Outputs

        wm_txt
            SH fiber response function for white matter
        wm_fod
            FOD SH coefficients for white matter
        gm_txt
            SH fiber response function for gray matter
        gm_fod
            FOD SH coefficients for gray matter
        csf_txt
            SH fiber response function for CSF
        csf_fod
            FOD SH coefficients for CSF
        fod_sh_mif
            The same file as wm_fod.


    Params

        response: dict
            parameters for estimating the response function. A minimal example would be
            ``{"algorithm": "dhollander"}``. Set ``fa`` to override the FA threshold.
        fod: dict
            parameters for dwi2fod. A minimal example would be
            ``{"algorithm": "msmt_csd", "max_sh": [8, 0, 0]}``.
            Set ``include_gm`` to false for WM and CSF only in MSMT-CSD,
            including single-shell data.
        mtnormalize: bool
            Should the FODs be mtnormalized?


    """
    workflow = Workflow(name=name)
    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    workflow.__desc__ = f'\n\n#### MRtrix3 Reconstruction{suffix_str}\n\n'

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'fod_sh_mif',
                'wm_odf',
                'wm_txt',
                'gm_odf',
                'gm_txt',
                'csf_odf',
                'csf_txt',
                'recon_scalars',
            ]
        ),
        name='outputnode',
    )
    outputnode.inputs.recon_scalars = []
    omp_nthreads = config.nipype.omp_nthreads

    # Response estimation
    response = params.get('response', {}).copy()
    response_algorithm = response.get('algorithm', 'dhollander')

    if response_algorithm == 'fast':
        response_algorithm = 'dhollander'

    response['algorithm'] = response_algorithm
    response['nthreads'] = omp_nthreads

    # The FOD algorithm determines whether GM and CSF responses are needed.
    # Response estimation-only workflows (no "fod" section) keep all three tissues.
    fod = params.get('fod', {}).copy()
    fod_algorithm = fod.get('algorithm', 'msmt_csd')
    using_multitissue = (not fod) or fod_algorithm in ('ss3t', 'msmt_csd')

    if 'fa' in response and response_algorithm != 'dhollander':
        raise ValueError('response.fa is only supported for dhollander response estimation.')

    include_gm = fod.get('include_gm', True)
    if not include_gm:
        if fod_algorithm != 'msmt_csd':
            raise ValueError('fod.include_gm: false requires the msmt_csd algorithm.')
        # Built-in specs list one lmax per output in WM, GM, CSF order.
        if 'max_sh' in fod:
            orders = fod['max_sh']
            if not isinstance(orders, (list, tuple)) or len(orders) not in (2, 3):
                raise ValueError('Two-tissue MSMT-CSD expects max_sh for WM and CSF.')
            fod['max_sh'] = [orders[0], orders[-1]]

    tissues = ('wm', 'gm', 'csf') if include_gm else ('wm', 'csf')
    if not using_multitissue:
        tissues = ('wm',)

    # Dhollander estimates all three responses even when the fit omits GM.
    response_tissues = tissues if response_algorithm == 'precomputed' else ('wm', 'gm', 'csf')
    tissue_str = 'Multi-tissue '
    if response_algorithm == 'csd' or len(response_tissues) == 1:
        tissue_str = 'Single-tissue '

    LOGGER.info('Response configuration: %s', response)

    create_mif = pe.Node(MRTrixIngress(), name='create_mif')
    workflow.connect([
        (inputnode, create_mif, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
            ('b_file', 'b_file'),
        ]),
    ])  # fmt:skip

    response_buffer = pe.Node(
        niu.IdentityInterface(fields=['wm_txt', 'gm_txt', 'csf_txt']),
        name='response_buffer',
    )
    workflow.connect([
        (response_buffer, outputnode, [
            ('wm_txt', 'wm_txt'),
            ('gm_txt', 'gm_txt'),
            ('csf_txt', 'csf_txt'),
        ]),
    ])  # fmt:skip

    seg_str = ''
    if response_algorithm == 'precomputed':
        workflow.__desc__ += (
            f'{tissue_str} fiber response functions were loaded from precomputed files. '
        )
        method_5tt = None

        # Fail at build time, rather than mid-run, if the spec is missing files
        # or uses relative paths.
        required_keys = [f'{tissue}_txt' for tissue in tissues]
        for key in required_keys:
            if not response.get(key):
                raise ValueError(
                    f'Precomputed responses in node "{name}" require "{key}" '
                    f'for the {fod_algorithm} FOD algorithm.'
                )

            if not os.path.isabs(response[key]):
                raise ValueError(
                    f'Precomputed response function "{key}: {response[key]}" in node '
                    f'"{name}" must be an absolute path.'
                )

        load_response_functions = pe.Node(
            LoadResponseFunctions(
                wm_file=response['wm_txt'],
                gm_file=response.get('gm_txt') if 'gm' in tissues else None,
                include_gm=include_gm,
                csf_file=response.get('csf_txt', None) if using_multitissue else None,
                using_multitissue=using_multitissue,
            ),
            name='load_response_functions',
        )
        workflow.connect([
            (load_response_functions, response_buffer, [
                (field, field) for field in required_keys
            ]),
        ])  # fmt:skip
    else:
        seg_str = f' using an unsupervised multi-tissue method {CITATIONS[response_algorithm]}'
        if response_algorithm == 'msmt_5tt':
            seg_str = f' using a T1w-based segmentation {CITATIONS[response_algorithm]}'

        workflow.__desc__ += (
            f'{tissue_str} fiber response functions were estimated using '
            f'the {response_algorithm} algorithm. '
        )

        if 'fa' in response:
            workflow.__desc__ += (
                f'The initial white matter separation used an FA threshold of {response["fa"]}. '
            )

        method_5tt = response.pop('method_5tt', 'dhollander')
        # Use dwi2response from 3Tissue for updated dhollander
        estimate_response = pe.Node(
            SS3TDwi2Response(**response),
            name='estimate_response',
            n_procs=omp_nthreads,
        )
        workflow.connect([
            (inputnode, estimate_response, [('dwi_mask', 'in_mask')]),
            (create_mif, estimate_response, [('mif_file', 'in_file')]),
            (estimate_response, response_buffer, [
                ('wm_file', 'wm_txt'),
                ('gm_file', 'gm_txt'),
                ('csf_file', 'csf_txt'),
            ]),
        ])  # fmt:skip

        if response_algorithm == 'msmt_5tt' and method_5tt == 'hsvs':
            workflow.connect([(inputnode, estimate_response, [('qsiprep_5tt_hsvs', 'mtt_file')])])
        elif response_algorithm == 'msmt_5tt':
            raise Exception('Unrecognized 5tt method: ' + method_5tt)

    if qsirecon_suffix:
        response_name = remove_non_alphanumeric(response_algorithm).lower()

        ds_wm_txt = pe.Node(
            DerivativesDataSink(
                dismiss_entities=('desc',),
                model=response_name,
                label='WM',
                suffix='response',
                extension='.txt',
                # metadata
                ResponseAlgorithm=response_algorithm,
                ResponseMethod=method_5tt,
            ),
            name='ds_wm_txt',
            run_without_submitting=True,
        )
        workflow.connect([(outputnode, ds_wm_txt, [('wm_txt', 'in_file')])])

    if qsirecon_suffix and 'gm' in response_tissues:
        ds_gm_txt = pe.Node(
            DerivativesDataSink(
                dismiss_entities=('desc',),
                model=response_name,
                label='GM',
                suffix='response',
                extension='.txt',
                # metadata
                ResponseAlgorithm=response_algorithm,
                ResponseMethod=method_5tt,
            ),
            name='ds_gm_txt',
            run_without_submitting=True,
        )
        workflow.connect([(outputnode, ds_gm_txt, [('gm_txt', 'in_file')])])

    if qsirecon_suffix and 'csf' in response_tissues:
        ds_csf_txt = pe.Node(
            DerivativesDataSink(
                dismiss_entities=('desc',),
                model=response_name,
                label='CSF',
                suffix='response',
                extension='.txt',
                # metadata
                ResponseAlgorithm=response_algorithm,
                ResponseMethod=method_5tt,
            ),
            name='ds_csf_txt',
            run_without_submitting=True,
        )
        workflow.connect([(outputnode, ds_csf_txt, [('csf_txt', 'in_file')])])

    # FOD estimation
    if not fod:
        # For response estimation-only workflows, do not estimate FOD
        return clean_datasinks(workflow, qsirecon_suffix)

    fod['algorithm'] = fod_algorithm
    fod['nthreads'] = omp_nthreads
    LOGGER.info('Using %d threads in MRtrix3', omp_nthreads)

    # Intensity normalize?
    run_mtnormalize = params.get('mtnormalize', True) and using_multitissue

    workflow.__desc__ += f"""FODs were estimated via constrained
spherical deconvolution (CSD, @originalcsd, @tournier2008csd){seg_str}.
"""

    if not include_gm:
        workflow.__desc__ += ' MSMT-CSD modeled only white matter and cerebrospinal fluid.'
        if response.get('fa') == 0.1:
            workflow.__desc__ += (
                ' The lower FA threshold and two-tissue fit were adapted from a multi-shell'
                ' infant study [@grotheer2022]. These settings accommodate the lower anisotropy'
                ' and reduced contrast between white and gray matter that can occur in'
                ' populations with limited myelination, such as young infants.'
            )

    if fod_algorithm in ('msmt_csd', 'csd'):
        estimate_fod = pe.Node(EstimateFOD(**fod), name='estimate_fod', n_procs=omp_nthreads)
        workflow.__desc__ += ' Reconstruction was done using MRtrix3 (@mrtrix3).'
    elif fod_algorithm == 'ss3t':
        estimate_fod = pe.Node(SS3TEstimateFOD(**fod), name='estimate_fod', n_procs=omp_nthreads)
        workflow.__desc__ += """ A single-shell-optimized multi-tissue CSD was performed using
MRtrix3Tissue (https://3Tissue.github.io), a fork of MRtrix3 (@mrtrix3)."""

    workflow.connect([
        (inputnode, estimate_fod, [('dwi_mask', 'mask_file')]),
        (create_mif, estimate_fod, [('mif_file', 'in_file')]),
        (response_buffer, estimate_fod, [
            (f'{tissue}_txt', f'{tissue}_txt') for tissue in tissues
        ]),
    ])  # fmt:skip

    odf_fields = [(f'{tissue}_odf', f'{tissue}_odf') for tissue in tissues]
    if not run_mtnormalize:
        workflow.connect([
            (estimate_fod, outputnode, [('wm_odf', 'fod_sh_mif'), *odf_fields]),
        ])  # fmt:skip
    else:
        intensity_norm = pe.Node(
            MTNormalize(
                nthreads=omp_nthreads,
                inlier_mask='inliers.nii.gz',
                norm_image='norm.nii.gz',
            ),
            name='intensity_norm',
            n_procs=omp_nthreads,
        )
        workflow.connect([
            (inputnode, intensity_norm, [('dwi_mask', 'mask_file')]),
            (estimate_fod, intensity_norm, odf_fields),
            (intensity_norm, outputnode, [
                ('wm_normed_odf', 'fod_sh_mif'),
                *((f'{tissue}_normed_odf', f'{tissue}_odf') for tissue in tissues),
            ]),
        ])  # fmt:skip
        workflow.__desc__ += ' FODs were intensity-normalized using mtnormalize (@mtnormalize).'

    if not config.execution.skip_odf_reports:
        # Make a visual report of the model
        plot_peaks = pe.Node(
            ReconPeaksReport(),
            name='plot_peaks',
            n_procs=omp_nthreads,
        )
        ds_report_peaks = pe.Node(
            DerivativesDataSink(
                desc='wmFOD',
                suffix='peaks',
                extension='.png',
            ),
            name='ds_report_peaks',
            run_without_submitting=True,
        )
        workflow.connect([
            (inputnode, plot_peaks, [
                ('dwi_ref', 'background_image'),
                ('odf_rois', 'odf_rois'),
                ('dwi_mask', 'mask_file'),
            ]),
            (plot_peaks, ds_report_peaks, [('peak_report', 'in_file')]),
        ])  # fmt:skip
        connect_anat_underlay(workflow, inputnode, plot_peaks, inputs_dict)

        # Plot targeted regions
        if inputs_dict.get('has_odf_rois'):
            ds_report_odfs = pe.Node(
                DerivativesDataSink(
                    desc='wmFOD',
                    suffix='odfs',
                    extension='.png',
                ),
                name='ds_report_odfs',
                run_without_submitting=True,
            )
            workflow.connect([(plot_peaks, ds_report_odfs, [('odf_report', 'in_file')])])

        fod_source, fod_key = (
            (estimate_fod, 'wm_odf') if not run_mtnormalize else (intensity_norm, 'wm_normed_odf')
        )
        workflow.connect([(fod_source, plot_peaks, [(fod_key, 'mif_file')])])

    if qsirecon_suffix:
        model_name = remove_non_alphanumeric(fod_algorithm).lower()
        ds_wm_odf = pe.Node(
            DerivativesDataSink(
                dismiss_entities=('desc',),
                model=model_name,
                param='fod',
                label='WM',
                suffix='dwimap',
                extension='.mif.gz',
                compress=True,
            ),
            name='ds_wm_odf',
            run_without_submitting=True,
        )
        workflow.connect([
            (outputnode, ds_wm_odf, [('wm_odf', 'in_file')]),
            (estimate_fod, ds_wm_odf, [('wm_odf_metadata', 'meta_dict')]),
        ])  # fmt:skip

        if 'gm' in tissues:
            ds_gm_odf = pe.Node(
                DerivativesDataSink(
                    dismiss_entities=('desc',),
                    model=model_name,
                    param='fod',
                    label='GM',
                    suffix='dwimap',
                    extension='.mif.gz',
                    compress=True,
                ),
                name='ds_gm_odf',
                run_without_submitting=True,
            )
            workflow.connect([
                (outputnode, ds_gm_odf, [('gm_odf', 'in_file')]),
                (estimate_fod, ds_gm_odf, [('gm_odf_metadata', 'meta_dict')]),
            ])  # fmt:skip

        if 'csf' in tissues:
            ds_csf_odf = pe.Node(
                DerivativesDataSink(
                    dismiss_entities=('desc',),
                    model=model_name,
                    param='fod',
                    label='CSF',
                    suffix='dwimap',
                    extension='.mif.gz',
                    compress=True,
                ),
                name='ds_csf_odf',
                run_without_submitting=True,
            )
            workflow.connect([
                (outputnode, ds_csf_odf, [('csf_odf', 'in_file')]),
                (estimate_fod, ds_csf_odf, [('csf_odf_metadata', 'meta_dict')]),
            ])  # fmt:skip

            if run_mtnormalize:
                ds_mt_norm = pe.Node(
                    DerivativesDataSink(
                        dismiss_entities=('desc',),
                        model='mtnorm',
                        param='norm',
                        suffix='dwimap',
                        compress=True,
                    ),
                    name='ds_mt_norm',
                    run_without_submitting=True,
                )
                workflow.connect([(intensity_norm, ds_mt_norm, [('norm_image', 'in_file')])])

                ds_inlier_mask = pe.Node(
                    DerivativesDataSink(
                        dismiss_entities=('desc',),
                        model='mtnorm',
                        param='inliermask',
                        suffix='dwimap',
                        compress=True,
                    ),
                    name='ds_inlier_mask',
                    run_without_submitting=True,
                )
                workflow.connect([(intensity_norm, ds_inlier_mask, [('inlier_mask', 'in_file')])])

    return clean_datasinks(workflow, qsirecon_suffix)


def init_global_tractography_wf(inputs_dict, name='mrtrix_recon', qsirecon_suffix='', params={}):
    """Run multi-shell, multi-tissue global tractography

    This workflow uses mrtrix tools to run csd on multishell data.

    Inputs

        dwi_file
            Preprocessed DWI series
        wm_txt
            SH fiber response function for white matter
        gm_txt
            SH fiber response function for gray matter
        csf_txt
            SH fiber response function for CSF

    Outputs

        global_wm_fod
            FOD SH image enhanced by global tractography
        global_iso_fod
            FOD SH coefficients for other tissue compartments.
        l1_penalty
             the residual data energy image, including the L1-penalty imposed
             by the particle potential


    """
    workflow = Workflow(name=name)
    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    workflow.__desc__ = (
        f'\n\n#### MRtrix3 Global Tractography{suffix_str}\n\n'
        "Global tractography was performed with MRtrix3's tckglobal command [@mrtrix3]. "
    )

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=recon_workflow_input_fields + ['gm_txt', 'wm_txt', 'csf_txt']
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=['fod_sh_mif', 'wm_odf', 'iso_fraction', 'tck_file', 'recon_scalars']
        ),
        name='outputnode',
    )

    outputnode.inputs.recon_scalars = []

    create_mif = pe.Node(MRTrixIngress(), name='create_mif')

    # Resample anat mask
    tck_global = pe.Node(GlobalTractography(**params), name='tck_global')
    workflow.connect([
        (inputnode, create_mif, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
            ('b_file', 'b_file'),
        ]),
        (create_mif, tck_global, [('mif_file', 'dwi_file')]),
        (inputnode, tck_global, [('dwi_mask', 'mask')]),
        (inputnode, tck_global, [
            ('wm_txt', 'wm_txt'),
            ('gm_txt', 'gm_txt'),
            ('csf_txt', 'csf_txt')]),
        (tck_global, outputnode, [
            ('wm_odf', 'wm_odf'),
            ('isotropic_fraction', 'isotropic_fraction'),
            ('tck_file', 'tck_file'),
            ('residual_energy', 'residual_energy'),
            ('wm_odf', 'fod_sh_mif'),
        ]),
    ])  # fmt:skip

    if qsirecon_suffix:
        ds_globalwm_odf = pe.Node(
            DerivativesDataSink(
                desc='globalwmFOD',
                extension='.mif.gz',
                compress=True,
            ),
            name='ds_globalwm_odf',
            run_without_submitting=True,
        )
        workflow.connect(outputnode, 'wm_odf',
                         ds_globalwm_odf, 'in_file')  # fmt:skip

        ds_isotropic_fraction = pe.Node(
            DerivativesDataSink(
                desc='ISOfraction',
                extension='.mif.gz',
            ),
            name='ds_isotropic_fraction',
            run_without_submitting=True,
        )
        workflow.connect(outputnode, 'isotropic_fraction',
                         ds_isotropic_fraction, 'in_file')  # fmt:skip

        ds_tck_file = pe.Node(
            DerivativesDataSink(
                desc='global',
                extension='.tck.gz',
                compress=True,
            ),
            name='ds_tck_file',
            run_without_submitting=True,
        )
        workflow.connect(outputnode, 'tck_file', ds_tck_file, 'in_file')  # fmt:skip

        ds_residual_energy = pe.Node(
            DerivativesDataSink(
                desc='residualEnergy',
                extension='.tck.gz',
                compress=True,
            ),
            name='ds_residual_energy',
            run_without_submitting=True,
        )
        workflow.connect(outputnode, 'residual_energy',
                         ds_residual_energy, 'in_file')  # fmt:skip

    return clean_datasinks(workflow, qsirecon_suffix)


def init_mrtrix_tractography_wf(
    inputs_dict, name='mrtrix_tracking', qsirecon_suffix='', params={}
):
    """Run tractography

    This workflow uses mrtrix tools to run csd on multishell data.

    Inputs

        fod_sh_mif
            mif file containing spherical harmonics for tractography

    Outputs

        global_wm_fod
            FOD SH image enhanced by global tractography
        global_iso_fod
            FOD SH coefficients for other tissue compartments.
        l1_penalty
             the residual data energy image, including the L1-penalty imposed
             by the particle potential


    """
    workflow = Workflow(name=name)

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields + ['fod_sh_mif']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['tck_file', 'sift_weights', 'mu', 'recon_scalars']),
        name='outputnode',
    )

    outputnode.inputs.recon_scalars = []
    omp_nthreads = config.nipype.omp_nthreads
    # Resample anat mask
    tracking_params = params.get('tckgen', {})
    tracking_params['nthreads'] = omp_nthreads
    use_sift2 = params.get('use_sift2', True)
    use_5tt = params.get('use_5tt', False)
    sift_params = params.get('sift2', {})
    sift_params['nthreads'] = omp_nthreads

    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    algorithm_str = (
        f' with the {tracking_params["algorithm"]} algorithm'
        if tracking_params.get('algorithm')
        else ''
    )
    count_str = (
        f', selecting {int(float(tracking_params["select"])):,} streamlines'
        if tracking_params.get('select')
        else ''
    )
    workflow.__desc__ = (
        f'\n\n#### MRtrix3 Tractography{suffix_str}\n\n'
        f"Tractography was performed with MRtrix3's tckgen command [@mrtrix3]{algorithm_str}"
        f'{count_str}.'
    )

    tracking = pe.Node(TckGen(**tracking_params), name='tractography', n_procs=omp_nthreads)
    workflow.connect([
        (inputnode, tracking, [
            ('fod_sh_mif', 'in_file'),
            ('fod_sh_mif', 'seed_dynamic'),
        ]),
        (tracking, outputnode, [('out_file', 'tck_file')]),
    ])  # fmt:skip

    if use_5tt:
        # The act_file inputs are optional, so without these checks a missing 5tt image would
        # silently result in tractography without anatomical constraints.
        method_5tt = params.get('method_5tt', 'hsvs')
        if method_5tt == 'fast':
            raise ValueError(
                f'Node "{name}" requests anatomically constrained tractography (ACT) with a '
                'FAST-based 5tt image (method_5tt: fast), which QSIRecon cannot create. '
                'Use an ACT-hsvs recon spec (requires --fs-subjects-dir) for ACT, or a noACT '
                'recon spec for tractography without anatomical constraints. '
                'In a custom recon spec, set "method_5tt: hsvs" and list "mrtrix_5tt_hsvs" in the '
                '"anatomical" section.'
            )

        if method_5tt != 'hsvs':
            raise ValueError(f'Unrecognized 5tt method: {method_5tt}')

        if not inputs_dict.get('has_qsiprep_5tt_hsvs', False):
            raise ValueError(
                f'Node "{name}" requests anatomically constrained tractography (use_5tt: true), '
                'but no HSVS 5tt image will be available. '
                'Add "mrtrix_5tt_hsvs" to the "anatomical" section of the recon spec and provide '
                'FreeSurfer data with --fs-subjects-dir, or set "use_5tt: false".'
            )

        connect_5tt = 'qsiprep_5tt_hsvs'
        workflow.__desc__ += (
            ' Tracking was anatomically constrained [ACT, @smith2012anatomically] by a '
            'five-tissue-type image from hybrid surface and volume segmentation '
            '[HSVS, @smith2020hybrid].'
        )
        workflow.connect(inputnode, connect_5tt, tracking, 'act_file')

    if use_sift2:
        workflow.__desc__ += ' Streamline weights were calculated with SIFT2 [@smith2015sift2].'

        tck_sift2 = pe.Node(SIFT2(**sift_params), name='tck_sift2', n_procs=omp_nthreads)
        workflow.connect([
            (inputnode, tck_sift2, [('fod_sh_mif', 'in_fod')]),
            (tracking, tck_sift2, [('out_file', 'in_tracks')]),
            (tck_sift2, outputnode, [
                ('out_mu', 'mu'),
                ('out_weights', 'sift_weights'),
            ]),
        ])  # fmt:skip

        if qsirecon_suffix:
            ds_sift_weights = pe.Node(
                DerivativesDataSink(
                    dismiss_entities=('desc',),
                    model='sift2',
                    suffix='streamlineweights',
                    extension='.csv',
                ),
                name='ds_sift_weights',
                run_without_submitting=True,
            )
            workflow.connect(outputnode, 'sift_weights', ds_sift_weights, 'in_file')

            ds_mu_file = pe.Node(
                DerivativesDataSink(
                    dismiss_entities=('desc',),
                    model='sift2',
                    suffix='mu',
                    extension='.txt',
                ),
                name='ds_mu_file',
                run_without_submitting=True,
            )
            workflow.connect(outputnode, 'mu', ds_mu_file, 'in_file')

        if use_5tt:
            workflow.connect(inputnode, connect_5tt, tck_sift2, 'act_file')

    if qsirecon_suffix:
        ds_tck_file = pe.Node(
            DerivativesDataSink(
                dismiss_entities=('desc',),
                model=remove_non_alphanumeric(tracking_params['algorithm']).lower(),
                suffix='streamlines',
                extension='.tck.gz',
                compress=True,
            ),
            name='ds_tck_file',
            run_without_submitting=True,
        )
        workflow.connect(outputnode, 'tck_file', ds_tck_file, 'in_file')

    return clean_datasinks(workflow, qsirecon_suffix)


def init_mrtrix_connectivity_wf(
    inputs_dict,
    name='mrtrix_connectivity',
    params={},
    qsirecon_suffix='',
):
    """Runs ``tck2connectome`` on a ``tck`` file.

    Inputs

        tck_file
            mrtrix3 tck file.

    Outputs

        matfile
            A MATLAB-format file with numerous connectivity matrices for each
            atlas.
    """
    workflow = Workflow(name=name)
    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    workflow.__desc__ = (
        f'\n\n#### MRtrix3 Connectivity{suffix_str}\n\n'
        'Connectivity matrices were calculated from the streamlines with '
        "MRtrix3's tck2connectome command [@mrtrix3]."
    )
    # BuildConnectome passes the SIFT2 weights only for measures that ask for them.
    weighted_measures = [
        param_set['measure']
        for param_set in params.get('tck2connectome', [])
        if param_set.get('use_sift_weights', False)
    ]
    if weighted_measures:
        workflow.__desc__ += (
            ' Streamlines were weighted by their SIFT2 weights in the '
            f'{", ".join(weighted_measures)} matrices, when the tractography computed them.'
        )

    workflow.__desc__ += ' '

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=recon_workflow_input_fields + ['tck_file', 'sift_weights', 'atlas_configs']
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['matfile', 'recon_scalars']),
        name='outputnode',
    )
    outputnode.inputs.recon_scalars = []

    calc_connectivity = pe.Node(
        MRTrixAtlasGraph(
            tracking_params=params.get('tck2connectome', {}),
            nthreads=config.nipype.omp_nthreads,
        ),
        name='calc_connectivity',
        n_procs=config.nipype.omp_nthreads,
    )
    workflow.connect([
        (inputnode, calc_connectivity, [
            ('tck_file', 'in_file'),
            ('sift_weights', 'in_weights'),
            ('atlas_configs', 'atlas_configs'),
        ]),
        (calc_connectivity, outputnode, [('connectivity_matfile', 'matfile')]),
    ])  # fmt:skip

    if not config.execution.skip_odf_reports:
        plot_connectivity = pe.Node(
            ConnectivityReport(),
            name='plot_connectivity',
            n_procs=config.nipype.omp_nthreads,
        )
        ds_report_connectivity = pe.Node(
            DerivativesDataSink(
                desc='MRtrix3Connectivity',
                suffix='matrices',
                extension='.svg',
            ),
            name='ds_report_connectivity',
            run_without_submitting=True,
        )
        workflow.connect([
            (calc_connectivity, plot_connectivity, [
                ('connectivity_matfile', 'connectivity_matfile'),
            ]),
            (plot_connectivity, ds_report_connectivity, [('out_report', 'in_file')]),
        ])  # fmt:skip

    if qsirecon_suffix:
        # Save the output in the outputs directory
        ds_connectivity = pe.Node(
            DerivativesDataSink(
                dismiss_entities=('desc',),
                suffix='connectivity',
            ),
            name=f'ds_{name}',
            run_without_submitting=True,
        )
        ds_exemplars = pe.Node(
            DerivativesDataSink(
                dismiss_entities=('desc',),
                suffix='exemplarbundles',
            ),
            name='ds_exemplars',
            run_without_submitting=True,
        )
        workflow.connect([
            (calc_connectivity, ds_connectivity, [('connectivity_matfile', 'in_file')]),
            (calc_connectivity, ds_exemplars, [('exemplar_files', 'in_file')]),
        ])  # fmt:skip

    return clean_datasinks(workflow, qsirecon_suffix)
