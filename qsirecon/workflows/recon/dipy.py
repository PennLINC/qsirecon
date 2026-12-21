"""
Dipy Reconstruction workflows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

"""

import logging

import nipype.pipeline.engine as pe
from dipy import __version__ as dipy_version
from nipype.interfaces import utility as niu
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces.bids import DerivativesDataSink
from ...interfaces.dipy import (
    FORCE_ALL_MAPS,
    BrainSuiteShoreReconstruction,
    FORCEReconstruction,
    KurtosisReconstruction,
    KurtosisReconstructionMicrostructure,
    KurtosisReconstructionMSDKI,
    MAPMRIReconstruction,
)
from ...interfaces.interchange import recon_workflow_input_fields
from ...interfaces.recon_scalars import (
    BrainSuite3dSHOREReconScalars,
    DIPYDKIReconScalars,
    DIPYFORCEReconScalars,
    DIPYMAPMRIReconScalars,
)
from ...interfaces.reports import ReconPeaksReport, ScalarReport
from ...utils.bids import clean_datasinks
from ...utils.boilerplate import build_documentation
from .utils import connect_anat_underlay, init_scalar_output_wf

LOGGER = logging.getLogger('nipype.interface')


def external_format_datasinks(qsirecon_suffix, params, wf):
    """Add datasinks for Dipy Reconstructions in other formats."""
    outputnode = wf.get_node('outputnode')
    if params['write_fibgz']:
        ds_fibgz = pe.Node(
            DerivativesDataSink(
                dismiss_entities=('desc',),
                suffix='dwimap',
                extension='.fib.gz',
                compress=True,
            ),
            name=f'ds_{qsirecon_suffix}_fibgz',
            run_without_submitting=True,
        )
        wf.connect(outputnode, 'fibgz',
                   ds_fibgz, 'in_file')  # fmt:skip

    if params['write_mif']:
        ds_mif = pe.Node(
            DerivativesDataSink(
                dismiss_entities=('desc',),
                suffix='dwimap',
                extension='.mif',
                compress=False,
            ),
            name=f'ds_{qsirecon_suffix}_mif',
            run_without_submitting=True,
        )
        wf.connect(outputnode, 'fod_sh_mif',
                   ds_mif, 'in_file')  # fmt:skip


def init_dipy_brainsuite_shore_recon_wf(
    inputs_dict,
    name='dipy_3dshore_recon',
    qsirecon_suffix='',
    params={},
):
    """Reconstruct EAPs, ODFs, using 3dSHORE (brainsuite-style basis set).

    Inputs

        *qsirecon outputs*

    Outputs

        shore_coeffs
            3dSHORE coefficients
        rtop
            Voxelwise Return-to-origin probability.
        rtap
            Voxelwise Return-to-axis probability.
        rtpp
            Voxelwise Return-to-plane probability.


    Params

        write_fibgz: bool
            True writes out a DSI Studio fib file
        write_mif: bool
            True writes out a MRTrix mif file with sh coefficients
        convert_to_multishell: str
            either "HCP", "ABCD", "lifespan" will resample the data with this scheme
        radial_order: int
            Radial order for spherical harmonics (even)
        zeta: float
            Zeta parameter for basis set.
        tau:float
            Diffusion parameter (default= 4 * np.pi**2)
        regularization
            "L2" or "L1". Default is "L2"
        lambdaN
            LambdaN parameter for L2 regularization. (default=1e-8)
        lambdaL
            LambdaL parameter for L2 regularization. (default=1e-8)
        regularization_weighting: int or "CV"
            L1 regualrization weighting. Default "CV" (use cross-validation).
            Can specify a static value to use in all voxels.
        l1_positive_constraint: bool
            Use positivity constraint.
        l1_maxiter
            Maximum number of iterations for L1 optization. (Default=1000)
        l1_alpha
            Alpha parameter for L1 optimization. (default=1.0)
        pos_grid: int
            Grid points for estimating EAP(default=11)
        pos_radius
            Radius for EAP estimation (default=20e-03)

    """
    workflow = Workflow(name=name)
    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    workflow.__desc__ = f'\n\n#### Dipy Reconstruction{suffix_str}\n\n'

    omp_nthreads = config.nipype.omp_nthreads
    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'shore_coeffs_image',
                'rtop_image',
                'alpha_image',
                'r2_image',
                'cnr_image',
                'regularization_image',
                'fibgz',
                'fod_sh_mif',
                'dwi_file',
                'bval_file',
                'bvec_file',
                'b_file',
                'recon_scalars',
            ]
        ),
        name='outputnode',
    )
    plot_reports = not config.execution.skip_odf_reports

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

    # Set deltas if we have them. Prevent only one from being defined
    if approximate_deltas:
        LOGGER.warning('Both "big_delta" and "small_delta" are required for precise 3dSHORE')
    else:
        params['big_delta'], params['small_delta'] = deltas

    recon_shore = pe.Node(BrainSuiteShoreReconstruction(**params), name='recon_shore')
    recon_scalars = pe.Node(
        BrainSuite3dSHOREReconScalars(qsirecon_suffix='name'),
        name='recon_scalars',
        run_without_submitting=True,
    )
    doing_extrapolation = params.get('extrapolate_scheme') in ('HCP', 'ABCD', 'DSIQ5')

    workflow.connect([
        (inputnode, recon_shore, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
            ('dwi_mask', 'mask_file'),
        ]),
        (recon_shore, outputnode, [
            ('shore_coeffs_image', 'shore_coeffs_image'),
            ('rtop_image', 'rtop_image'),
            ('alpha_image', 'alpha_image'),
            ('r2_image', 'r2_image'),
            ('cnr_image', 'cnr_image'),
            ('regularization_image', 'regularization_image'),
            ('fibgz', 'fibgz'),
            ('fod_sh_mif', 'fod_sh_mif'),
            ('extrapolated_dwi', 'dwi_file'),
            ('extrapolated_bvals', 'bval_file'),
            ('extrapolated_bvecs', 'bvec_file'),
            ('extrapolated_b', 'b_file'),
        ]),
        (recon_shore, recon_scalars, [
            ('rtop_image', 'rtop_file'),
            ('alpha_image', 'alpha_image'),
            ('r2_image', 'r2_image'),
            ('cnr_image', 'cnr_image'),
            ('regularization_image', 'regularization_image'),
        ]),
        (recon_scalars, outputnode, [('scalar_info', 'recon_scalars')]),
    ])  # fmt:skip

    if plot_reports:
        plot_peaks = pe.Node(
            ReconPeaksReport(),
            name='plot_peaks',
            n_procs=omp_nthreads,
        )
        ds_report_peaks = pe.Node(
            DerivativesDataSink(
                desc='3dSHOREODF',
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
            (recon_shore, plot_peaks, [
                ('odf_directions', 'directions_file'),
                ('odf_amplitudes', 'odf_file'),
            ]),
            (plot_peaks, ds_report_peaks, [('peak_report', 'in_file')]),
        ])  # fmt:skip
        connect_anat_underlay(workflow, inputnode, plot_peaks, inputs_dict)

    # Plot targeted regions
    if inputs_dict.get('has_odf_rois') and plot_reports:
        ds_report_odfs = pe.Node(
            DerivativesDataSink(
                desc='3dSHOREODF',
                suffix='odfs',
                extension='.png',
            ),
            name='ds_report_odfs',
            run_without_submitting=True,
        )
        workflow.connect([(plot_peaks, ds_report_odfs, [('odf_report', 'in_file')])])

    if qsirecon_suffix:
        external_format_datasinks(qsirecon_suffix, params, workflow)

        ds_rtop = pe.Node(
            DerivativesDataSink(
                desc='rtop',
                extension='.nii.gz',
                compress=True,
            ),
            name='ds_bsshore_rtop',
            run_without_submitting=True,
        )
        workflow.connect([(outputnode, ds_rtop, [('rtop_image', 'in_file')])])

        ds_coeff = pe.Node(
            DerivativesDataSink(
                desc='SHOREcoeff',
                extension='.nii.gz',
                compress=True,
            ),
            name='ds_bsshore_coeff',
            run_without_submitting=True,
        )
        workflow.connect([(outputnode, ds_coeff, [('shore_coeffs_image', 'in_file')])])

        ds_alpha = pe.Node(
            DerivativesDataSink(
                desc='L1alpha',
                extension='.nii.gz',
                compress=True,
            ),
            name='ds_bsshore_alpha',
            run_without_submitting=True,
        )
        workflow.connect([(outputnode, ds_alpha, [('alpha_image', 'in_file')])])

        ds_r2 = pe.Node(
            DerivativesDataSink(
                desc='r2',
                extension='.nii.gz',
                compress=True,
            ),
            name='ds_bsshore_r2',
            run_without_submitting=True,
        )
        workflow.connect([(outputnode, ds_r2, [('r2_image', 'in_file')])])

        ds_cnr = pe.Node(
            DerivativesDataSink(
                desc='CNR',
                extension='.nii.gz',
                compress=True,
            ),
            name='ds_bsshore_cnr',
            run_without_submitting=True,
        )
        workflow.connect([(outputnode, ds_cnr, [('cnr_image', 'in_file')])])

        ds_regl = pe.Node(
            DerivativesDataSink(
                desc='regularization',
                extension='.nii.gz',
                compress=True,
            ),
            name='ds_bsshore_regl',
            run_without_submitting=True,
        )
        workflow.connect([(outputnode, ds_regl, [('regularization_image', 'in_file')])])

        if doing_extrapolation:
            ds_extrap_dwi = pe.Node(
                DerivativesDataSink(
                    desc='extrapolated',
                    extension='.nii.gz',
                    compress=True,
                ),
                name='ds_extrap_dwi',
                run_without_submitting=True,
            )
            workflow.connect([(outputnode, ds_extrap_dwi, [('dwi_file', 'in_file')])])

            ds_extrap_bval = pe.Node(
                DerivativesDataSink(
                    desc='extrapolated',
                    extension='.bval',
                ),
                name='ds_extrap_bval',
                run_without_submitting=True,
            )
            workflow.connect([(outputnode, ds_extrap_bval, [('bval_file', 'in_file')])])

            ds_extrap_bvec = pe.Node(
                DerivativesDataSink(
                    desc='extrapolated',
                    extension='.bvec',
                ),
                name='ds_extrap_bvec',
                run_without_submitting=True,
            )
            workflow.connect([(outputnode, ds_extrap_bvec, [('bvec_file', 'in_file')])])

            ds_extrap_b = pe.Node(
                DerivativesDataSink(
                    desc='extrapolated',
                    extension='.b',
                ),
                name='ds_extrap_b',
                run_without_submitting=True,
            )
            workflow.connect([(outputnode, ds_extrap_b, [('b_file', 'in_file')])])

    return clean_datasinks(workflow, qsirecon_suffix)


def init_dipy_mapmri_recon_wf(
    inputs_dict,
    name='dipy_mapmri_recon',
    qsirecon_suffix='',
    params={},
):
    """Reconstruct EAPs, ODFs, using 3dSHORE (brainsuite-style basis set).

    Inputs

        *qsirecon outputs*

    Outputs

        shore_coeffs
            3dSHORE coefficients
        rtop
            Voxelwise Return-to-origin probability.
        rtap
            Voxelwise Return-to-axis probability.
        rtpp
            Voxelwise Return-to-plane probability.
        msd
            Voxelwise MSD
        qiv
            q-space inverse variance
        lapnorm
            Voxelwise norm of the Laplacian

    Params

        write_fibgz: bool
            True writes out a DSI Studio fib file
        write_mif: bool
            True writes out a MRTrix mif file with sh coefficients
        radial_order: int
            An even integer that represent the order of the basis
        laplacian_regularization: bool
            Regularize using the Laplacian of the MAP-MRI basis.
        laplacian_weighting: str or scalar
            The string 'GCV' makes it use generalized cross-validation to find
            the regularization weight. A scalar sets the regularization
            weight to that value and an array will make it selected the
            optimal weight from the values in the array.
        positivity_constraint: bool
            Constrain the propagator to be positive.
        pos_grid: int
            Grid points for estimating EAP(default=15)
        pos_radius
            Radius for EAP estimation (default=20e-03) or "adaptive"
        anisotropic_scaling : bool,
            If True, uses the standard anisotropic MAP-MRI basis. If False,
            uses the isotropic MAP-MRI basis (equal to 3D-SHORE).
        eigenvalue_threshold : float,
            Sets the minimum of the tensor eigenvalues in order to avoid
            stability problem.
        bval_threshold : float,
            Sets the b-value threshold to be used in the scale factor
            estimation. In order for the estimated non-Gaussianity to have
            meaning this value should set to a lower value (b<2000 s/mm^2)
            such that the scale factors are estimated on signal points that
            reasonably represent the spins at Gaussian diffusion.
        dti_scale_estimation : bool,
            Whether or not DTI fitting is used to estimate the isotropic scale
            factor for isotropic MAP-MRI.
            When set to False the algorithm presets the isotropic tissue
            diffusivity to static_diffusivity. This vastly increases fitting
            speed but at the cost of slightly reduced fitting quality. Can
            still be used in combination with regularization and constraints.
        static_diffusivity : float,
            the tissue diffusivity that is used when dti_scale_estimation is
            set to False. The default is that of typical white matter
            D=0.7e-3 _[5].
        cvxpy_solver : str, optional
            cvxpy solver name. Optionally optimize the positivity constraint
            with a particular cvxpy solver. See http://www.cvxpy.org/ for
            details.
            Default: None (cvxpy chooses its own solver)
    """
    workflow = Workflow(name=name)
    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    workflow.__desc__ = (
        f'\n\n#### DIPY Reconstruction{suffix_str}\n\n'
        'Mean Apparent Propagator MRI (MAPMRI) reconstruction was performed with '
        f'DIPY {dipy_version} [@dipy].'
    )

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'mapcoeffs',
                'rtop',
                'rtap',
                'rtpp',
                'fibgz',
                'fod_sh_mif',
                'ngpar',
                'ngperp',
                'ng',
                'qiv',
                'lapnorm',
                'msd',
                'recon_scalars',
            ]
        ),
        name='outputnode',
    )

    # Do we have deltas?
    deltas, deltas_string = infer_deltas(inputs_dict.get('dwi_metadata', {}), params)
    workflow.__desc__ += deltas_string
    if deltas is not None:
        params['big_delta'], params['small_delta'] = deltas

    plot_reports = not config.execution.skip_odf_reports
    omp_nthreads = config.nipype.omp_nthreads
    recon_map = pe.Node(MAPMRIReconstruction(**params), name='recon_map')
    workflow.__desc__ += ' ' + build_documentation(recon_map)
    recon_scalars = pe.Node(
        DIPYMAPMRIReconScalars(dismiss_entities=['desc'], qsirecon_suffix=name),
        name='recon_scalars',
        run_without_submitting=True,
    )
    workflow.connect([
        (inputnode, recon_map, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
            ('dwi_mask', 'mask_file'),
        ]),
        (recon_map, outputnode, [
            ('mapcoeffs', 'mapcoeffs'),
            ('rtop', 'rtop'),
            ('rtap', 'rtap'),
            ('rtpp', 'rtpp'),
            ('ngpar', 'ngpar'),
            ('ngperp', 'ngperp'),
            ('msd', 'msd'),
            ('ng', 'ng'),
            ('qiv', 'qiv'),
            ('lapnorm', 'lapnorm'),
            ('fibgz', 'fibgz'),
            ('fod_sh_mif', 'fod_sh_mif'),
        ]),
        (recon_map, recon_scalars, [
            ('rtop', 'rtop'),
            ('rtop_metadata', 'rtop_metadata'),
            ('rtap', 'rtap'),
            ('rtap_metadata', 'rtap_metadata'),
            ('rtpp', 'rtpp'),
            ('rtpp_metadata', 'rtpp_metadata'),
            ('ng', 'ng'),
            ('ng_metadata', 'ng_metadata'),
            ('ngpar', 'ngpar'),
            ('ngpar_metadata', 'ngpar_metadata'),
            ('ngperp', 'ngperp'),
            ('ngperp_metadata', 'ngperp_metadata'),
            ('msd', 'msd'),
            ('msd_metadata', 'msd_metadata'),
            ('qiv', 'qiv'),
            ('qiv_metadata', 'qiv_metadata'),
            ('lapnorm', 'lapnorm'),
            ('lapnorm_metadata', 'lapnorm_metadata'),
            ('mapcoeffs', 'mapcoeffs'),
            ('mapcoeffs_metadata', 'mapcoeffs_metadata'),
        ]),
    ])  # fmt:skip

    if plot_reports:
        plot_peaks = pe.Node(
            ReconPeaksReport(),
            name='plot_peaks',
            n_procs=omp_nthreads,
        )
        ds_report_peaks = pe.Node(
            DerivativesDataSink(
                desc='MAPLMRIODF',
                suffix='peaks',
                extension='.png',
            ),
            name='ds_report_peaks',
            run_without_submitting=True,
        )
        workflow.connect([
            (inputnode, plot_peaks, [
                ('dwi_mask', 'mask_file'),
                ('dwi_ref', 'background_image'),
                ('odf_rois', 'odf_rois')]),
            (recon_map, plot_peaks, [
                ('odf_directions', 'directions_file'),
                ('odf_amplitudes', 'odf_file')]),
            (plot_peaks, ds_report_peaks, [('peak_report', 'in_file')]),
        ])  # fmt:skip
        connect_anat_underlay(workflow, inputnode, plot_peaks, inputs_dict)

    # Plot targeted regions
    if inputs_dict.get('has_odf_rois') and plot_reports:
        ds_report_odfs = pe.Node(
            DerivativesDataSink(
                desc='MAPLMRIODF',
                suffix='odfs',
                extension='.png',
            ),
            name='ds_report_odfs',
            run_without_submitting=True,
        )
        workflow.connect([(plot_peaks, ds_report_odfs, [('odf_report', 'in_file')])])

    if qsirecon_suffix:
        external_format_datasinks(qsirecon_suffix, params, workflow)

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


def init_dipy_dki_recon_wf(inputs_dict, name='dipy_dki_recon', qsirecon_suffix='', params={}):
    """Fit DKI.

    This workflow corresponds to the "DKI_reconstruction" pipeline action.

    Parameters
    ----------
    inputs_dict : dict
        Dictionary containing the input node fields.
    name : str
        Name of the workflow.
    qsirecon_suffix : str
        Suffix for the qsirecon outputs.
    params : dict
        Dictionary containing the parameters for the workflow.
        Parameters that can be passed to the workflow are:

        - wmti : bool
            Whether to compute microstructural metrics.
        - write_fibgz : bool
            Whether to write out a DSI Studio fib file.
        - write_mif : bool
            Whether to write out a MRTrix mif file with sh coefficients.
        - radial_order : int
            An even integer that represents the order of the basis.

    Outputs
    -------
    tensor : str
        Path to the tensor file.
    fa : str
        Path to the FA file.
    md : str
        Path to the MD file.
    rd : str
        Path to the RD file.
    ad : str
        Path to the AD file.
    color_fa : str
        Path to the color FA file.
    kfa : str
        Path to the KFA file.
    mk : str
        Path to the MK file.
    ak : str
        Path to the AK file.
    rk : str
        Path to the RK file.
    mkt : str
        Path to the MKT file.
    awf : str
        Only if wmti is True
    rde : str
        Only if wmti is True
    tortuosity : str
        Only if wmti is True
    trace : str
        Only if wmti is True
    recon_scalars : str
        Path to the recon_scalars file.

    See also
    --------
    :class:`qsirecon.interfaces.dipy.KurtosisReconstruction`
    :class:`qsirecon.interfaces.dipy.KurtosisReconstructionMicrostructure`
    :class:`qsirecon.interfaces.recon_scalars.DIPYDKIReconScalars`
    """
    workflow = Workflow(name=name)
    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    workflow.__desc__ = f'\n\n#### Dipy Reconstruction{suffix_str}\n\n'

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'tensor',
                'colorFA',
                'evecs',
                'evals',
                'kt',
                'ad',
                'ak',
                'fa',
                'kfa',
                'linearity',
                'md',
                'mk',
                'mkt',
                'planarity',
                'rd',
                'rk',
                'sphericity',
                # Only if wmti is True
                'dkimicro_ad',
                'dkimicro_ade',
                'dkimicro_awf',
                'dkimicro_axonald',
                'dkimicro_kfa',
                'dkimicro_md',
                'dkimicro_rd',
                'dkimicro_rde',
                'dkimicro_tortuosity',
                'dkimicro_trace',
                # Only if msdki is True
                'msdki_msd',
                'msdki_msk',
                'msdki_di',
                'msdki_awf',
                'msdki_mfa',
                # Aggregated scalars
                'recon_scalars',
            ]
        ),
        name='outputnode',
    )
    recon_scalars = pe.Node(
        DIPYDKIReconScalars(qsirecon_suffix=qsirecon_suffix),
        run_without_submitting=True,
        name='recon_scalars',
    )

    plot_reports = not config.execution.skip_odf_reports
    micro_metrics = params.pop('wmti', False)
    msdki_metrics = params.pop('msdki', False)

    recon_dki = pe.Node(KurtosisReconstruction(**params), name='recon_dki')

    workflow.connect([
        (inputnode, recon_dki, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
            ('dwi_mask', 'mask_file'),
        ]),
        (recon_dki, outputnode, [
            ('tensor', 'tensor'),
            ('fibgz', 'fibgz'),
            ('ad', 'ad'),
            ('ak', 'ak'),
            ('colorFA', 'colorFA'),
            ('evecs', 'evecs'),
            ('evals', 'evals'),
            ('kt', 'kt'),
            ('fa', 'fa'),
            ('kfa', 'kfa'),
            ('linearity', 'linearity'),
            ('md', 'md'),
            ('mk', 'mk'),
            ('mkt', 'mkt'),
            ('planarity', 'planarity'),
            ('rd', 'rd'),
            ('rk', 'rk'),
            ('sphericity', 'sphericity'),
        ]),
        (recon_dki, recon_scalars, [
            ('ad', 'dki_ad'),
            ('ak', 'dki_ak'),
            ('fa', 'dki_fa'),
            ('kfa', 'dki_kfa'),
            ('linearity', 'dki_linearity'),
            ('md', 'dki_md'),
            ('mk', 'dki_mk'),
            ('mkt', 'dki_mkt'),
            ('planarity', 'dki_planarity'),
            ('rd', 'dki_rd'),
            ('rk', 'dki_rk'),
            ('sphericity', 'dki_sphericity'),
        ]),
    ])  # fmt:skip

    if micro_metrics:
        recon_dkimicro = pe.Node(
            KurtosisReconstructionMicrostructure(**params),
            name='recon_dkimicro',
        )
        # Only produce microstructural metrics if wmti is True
        workflow.connect([
            (inputnode, recon_dkimicro, [
                ('dwi_file', 'dwi_file'),
                ('bval_file', 'bval_file'),
                ('bvec_file', 'bvec_file'),
                ('dwi_mask', 'mask_file'),
            ]),
            (recon_dkimicro, outputnode, [
                ('ad', 'dkimicro_ad'),
                ('ade', 'dkimicro_ade'),
                ('awf', 'dkimicro_awf'),
                ('axonald', 'dkimicro_axonald'),
                ('kfa', 'dkimicro_kfa'),
                ('md', 'dkimicro_md'),
                ('rd', 'dkimicro_rd'),
                ('rde', 'dkimicro_rde'),
                ('tortuosity', 'dkimicro_tortuosity'),
                ('trace', 'dkimicro_trace'),
            ]),
            (recon_dkimicro, recon_scalars, [
                ('ad', 'dkimicro_ad'),
                ('ade', 'dkimicro_ade'),
                ('awf', 'dkimicro_awf'),
                ('axonald', 'dkimicro_axonald'),
                ('kfa', 'dkimicro_kfa'),
                ('md', 'dkimicro_md'),
                ('rd', 'dkimicro_rd'),
                ('rde', 'dkimicro_rde'),
                ('tortuosity', 'dkimicro_tortuosity'),
                ('trace', 'dkimicro_trace'),
            ]),
        ])  # fmt:skip

    if msdki_metrics:
        recon_msdki = pe.Node(
            KurtosisReconstructionMSDKI(**params),
            name='recon_msdki',
        )
        # Only produce MSDKI metrics if msdki is True
        workflow.connect([
            (inputnode, recon_msdki, [
                ('dwi_file', 'dwi_file'),
                ('bval_file', 'bval_file'),
                ('bvec_file', 'bvec_file'),
                ('dwi_mask', 'mask_file'),
            ]),
            (recon_msdki, outputnode, [
                ('msd', 'msdki_msd'),
                ('msk', 'msdki_msk'),
                ('di', 'msdki_di'),
                ('awf', 'msdki_awf'),
                ('mfa', 'msdki_mfa'),
            ]),
            (recon_msdki, recon_scalars, [
                ('msd', 'msdki_msd'),
                ('msk', 'msdki_msk'),
                ('di', 'msdki_di'),
                ('awf', 'msdki_awf'),
                ('mfa', 'msdki_mfa'),
            ]),
        ])  # fmt:skip

    if plot_reports and False:
        plot_peaks = pe.Node(
            ReconPeaksReport(peaks_only=True),
            name='plot_peaks',
            n_procs=config.nipype.omp_nthreads,
        )
        ds_report_peaks = pe.Node(
            DerivativesDataSink(
                desc='DKI',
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
            (recon_dki, plot_peaks, [
                ('odf_directions', 'directions_file'),
                ('odf_amplitudes', 'odf_file'),
            ]),
            (plot_peaks, ds_report_peaks, [('peak_report', 'in_file')]),
        ])  # fmt:skip
        connect_anat_underlay(workflow, inputnode, plot_peaks, inputs_dict)

    if qsirecon_suffix:
        external_format_datasinks(qsirecon_suffix, params, workflow)

        # Non-scalar tensor outputs (4D / RGB) are saved directly via
        # DerivativesDataSink so they are excluded from recon_scalars,
        # ScalarReport, and downstream scalar mapping (bundles/atlases/templates).
        dki_model_meta = {
            'Description': 'Diffusion Kurtosis Imaging (DKI)',
            'URL': 'https://pubmed.ncbi.nlm.nih.gov/34349631/',
        }
        dki_tensor_datasinks = [
            (
                'dki_tensor',
                'tensor',
                'tensor',
                'Diffusion tensor (lower triangular symmetric matrix) from a DKI fit',
            ),
            (
                'dki_dec',
                'colorFA',
                'dec',
                'Directionally encoded color FA map from a DKI fit',
            ),
            (
                'dki_evec',
                'evecs',
                'evec',
                'Diffusion tensor eigenvectors (9 volumes: e1, e2, e3) from a DKI fit',
            ),
            (
                'dki_eval',
                'evals',
                'eval',
                'Diffusion tensor eigenvalues (3 volumes) from a DKI fit',
            ),
            (
                'dki_kt',
                'kt',
                'kt',
                'Kurtosis tensor (15 independent components) from a DKI fit',
            ),
        ]
        for ds_suffix, src_field, param, desc in dki_tensor_datasinks:
            ds_node = pe.Node(
                DerivativesDataSink(
                    dismiss_entities=['desc'],
                    datatype='dwi',
                    suffix='dwimap',
                    extension='nii.gz',
                    compress=True,
                    model='dki',
                    param=param,
                    meta_dict={
                        'Description': desc,
                        'Model': dki_model_meta,
                    },
                ),
                name=f'ds_{ds_suffix}',
                run_without_submitting=True,
            )
            workflow.connect([(outputnode, ds_node, [(src_field, 'in_file')])])

        scalar_output_wf = init_scalar_output_wf()
        workflow.connect([
            (inputnode, scalar_output_wf, [('dwi_file', 'inputnode.source_file')]),
            (recon_scalars, scalar_output_wf, [('scalar_info', 'inputnode.scalar_configs')]),
        ])  # fmt:skip

        plot_scalars = pe.Node(
            ScalarReport(),
            name='plot_scalars',
            n_procs=1,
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


def infer_deltas(metadata, params):
    """Infer deltas from available information."""
    deltas = (params.get('big_delta', None), params.get('small_delta', None))
    deltas_source = None
    approximate_deltas = None in deltas
    if approximate_deltas:
        deltas = (
            metadata.get('LargeDelta', None),
            metadata.get('SmallDelta', None),
        )
        approximate_deltas = None in deltas
        deltas_source = 'dwi_metadata' if not approximate_deltas else None
    else:
        deltas_source = 'spec'

    # Set deltas if we have them. Prevent only one from being defined
    if approximate_deltas:
        LOGGER.warning(
            'Both "big_delta" and "small_delta" are recommended for precise reconstruction.'
        )
        deltas = None

    if deltas_source == 'spec':
        deltas_string = (
            f' Big Delta was set to {deltas[0]} and Small Delta was set to {deltas[1]}, '
            'based on hardcoded values in the reconstruction specification.'
        )
    elif deltas_source == 'dwi_metadata':
        deltas_string = (
            f' Big Delta was set to {deltas[0]} and Small Delta was set to {deltas[1]}, '
            'based on the DWI metadata.'
        )
    else:
        deltas_string = (
            ' Delta information was not provided, resulting in possibly imprecise MAPMRI '
            'reconstruction.'
        )
    return deltas, deltas_string


def init_dipy_force_recon_wf(inputs_dict, name='dipy_force_recon', qsirecon_suffix='', params={}):
    """Fit the FORCE model.

    This workflow corresponds to the "FORCE_reconstruction" pipeline action.

    FORCE simulates a library of voxels with known microstructure for this subject's
    gradient scheme and matches each measured voxel against it, so the microstructure of
    the closest simulation becomes the estimate. Every map it produces is registered as a
    mappable scalar, so downstream ``bundle_map``, ``template_map`` and
    ``parcellate_scalars`` nodes can pick them up with ``scalars_from``.

    Parameters
    ----------
    inputs_dict : dict
        Dictionary containing the input node fields.
    name : str
        Name of the workflow.
    qsirecon_suffix : str
        Suffix for the qsirecon outputs.
    params : dict
        Dictionary containing the parameters for the workflow. These are passed straight
        to :class:`qsirecon.interfaces.dipy.FORCEReconstruction`, so see that interface
        for the full list. The most consequential are:

        - simulations_file : str
            Path to a pre-generated simulation library (.npz) for this gradient scheme.
            When omitted, a library is generated at run time and written to the node's
            working directory, or to ``$DIPY_HOME/force_simulations`` if the user has
            set ``DIPY_HOME``. Supplying a library is what makes the fit reproducible,
            since generation is seeded non-deterministically.
        - num_simulations : int
            Number of simulated voxels in the library.
        - n_neighbors : int
            Number of library entries retrieved per voxel.
        - use_posterior : bool
            Estimate parameters as a posterior mean over the retrieved neighbors instead
            of taking the single best match.
        - compute_dki : bool
            Derive kurtosis metrics for each simulation. Requires at least two non-zero
            shells.
        - uncertainty_maps : bool
            Also write the 28 per-parameter uncertainty and ambiguity maps.

    Outputs
    -------
    'fa : str',
    'md : str',
    'rd : str',
    'wm_fraction : str',
    'gm_fraction : str',
    'csf_fraction : str',
    'num_fibers : str',
    'dispersion : str',
    'nd : str',
    'ufa_wm : str',
    'ufa_voxel : str',
    'ak : str',
    'rk : str',
    'mk : str',
    'kfa : str',
    'uncertainty : str',
    'ambiguity : str',
        Path to the corresponding scalar map.
    recon_scalars : list of dict
        Scalar configs for the maps produced here, for downstream scalar mapping.

    See also
    --------
    :class:`qsirecon.interfaces.dipy.FORCEReconstruction`
    :class:`qsirecon.interfaces.recon_scalars.DIPYFORCEReconScalars`
    """
    workflow = Workflow(name=name)
    suffix_str = f' (outputs written to qsirecon-{qsirecon_suffix})' if qsirecon_suffix else ''
    workflow.__desc__ = (
        f'\n\n#### DIPY Reconstruction{suffix_str}\n\n'
        'FORCE (FORward modeling for Complex microstructure Estimation) reconstruction '
        f'was performed with DIPY {dipy_version} [@dipy; @force].'
    )

    inputnode = pe.Node(
        niu.IdentityInterface(fields=recon_workflow_input_fields), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'fa',
                'md',
                'rd',
                'wm_fraction',
                'gm_fraction',
                'csf_fraction',
                'num_fibers',
                'dispersion',
                'nd',
                'ufa_wm',
                'ufa_voxel',
                'ak',
                'rk',
                'mk',
                'kfa',
                'uncertainty',
                'ambiguity',
                # Only if uncertainty_maps is True, and only with DIPY >= 1.12.1
                'uncertainty_fa',
                'ambiguity_fa',
                'uncertainty_md',
                'ambiguity_md',
                'uncertainty_rd',
                'ambiguity_rd',
                'uncertainty_wm_fraction',
                'ambiguity_wm_fraction',
                'uncertainty_gm_fraction',
                'ambiguity_gm_fraction',
                'uncertainty_csf_fraction',
                'ambiguity_csf_fraction',
                'uncertainty_num_fibers',
                'ambiguity_num_fibers',
                'uncertainty_dispersion',
                'ambiguity_dispersion',
                'uncertainty_nd',
                'ambiguity_nd',
                'uncertainty_ufa_voxel',
                'ambiguity_ufa_voxel',
                'uncertainty_ak',
                'ambiguity_ak',
                'uncertainty_rk',
                'ambiguity_rk',
                'uncertainty_mk',
                'ambiguity_mk',
                'uncertainty_kfa',
                'ambiguity_kfa',
                # Aggregated scalars
                'recon_scalars',
            ]
        ),
        name='outputnode',
    )
    # ``dismiss_entities=['desc']`` is required because the FORCE scalar metadata uses
    # the ``desc`` entity to distinguish a parameter from its uncertainty and ambiguity
    # maps, and ReconScalars raises if that collides with the source file's own entities.
    recon_scalars = pe.Node(
        DIPYFORCEReconScalars(dismiss_entities=['desc'], qsirecon_suffix=qsirecon_suffix),
        run_without_submitting=True,
        name='recon_scalars',
    )

    omp_nthreads = config.nipype.omp_nthreads
    # Library generation is the expensive part and parallelizes internally. Default it to
    # the node's own allocation so it cooperates with Nipype's scheduler rather than
    # grabbing every core.
    params.setdefault('num_cpus', omp_nthreads)
    recon_force = pe.Node(FORCEReconstruction(**params), name='recon_force', n_procs=omp_nthreads)
    workflow.__desc__ += ' ' + build_documentation(recon_force)

    workflow.connect([
        (inputnode, recon_force, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
            ('dwi_mask', 'mask_file'),
        ]),
    ])  # fmt:skip

    # Every map name is identical across the interface, the outputnode and the
    # ReconScalars input traits, so the connections are one-to-one. Maps the installed
    # DIPY does not produce simply stay undefined and are skipped downstream.
    map_connections = [(map_name, map_name) for map_name in FORCE_ALL_MAPS]
    workflow.connect([
        (recon_force, outputnode, map_connections),
        (recon_force, recon_scalars, map_connections),
    ])  # fmt:skip

    if qsirecon_suffix:
        scalar_output_wf = init_scalar_output_wf()
        workflow.connect([
            (inputnode, scalar_output_wf, [('dwi_file', 'inputnode.source_file')]),
            (recon_scalars, scalar_output_wf, [('scalar_info', 'inputnode.scalar_configs')]),
        ])  # fmt:skip

        plot_scalars = pe.Node(
            ScalarReport(),
            name='plot_scalars',
            n_procs=1,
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
