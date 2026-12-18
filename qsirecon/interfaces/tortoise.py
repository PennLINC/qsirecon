"""
Wrappers for the TORTOISE programs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

import json
import logging
import os
import os.path as op
import subprocess

import nibabel as nb
import nilearn.image as nim
import numpy as np
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    CommandLine,
    CommandLineInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)
from nipype.utils.filemanip import fname_presuffix

from ..utils.boilerplate import ConditionalDoc
from .ingress import find_qsiprep_noise_map

LOGGER = logging.getLogger('nipype.interface')


def check_restore_noise_map(dwi_file, dwi_img, noise_map=None, noise_map_json=None):
    """Validate the RESTORE noise-map sidecar and image grid without reading voxel data."""
    if not all(isdefined(path) and path for path in (noise_map, noise_map_json)):
        raise ValueError(
            f'RESTORE requires a matching QSIPrep noise standard deviation map and JSON '
            f'sidecar (*_stat-std_desc-noise_dwimap) for {dwi_file}. Use QSIPrep 26.2.0 or '
            'later with dwidenoise, dwidenoise2, or svht. Patch2Self provides residual RMS.'
        )

    with open(noise_map_json, encoding='utf-8') as fobj:
        metadata = json.load(fobj)
    if not isinstance(metadata, dict):
        raise ValueError(
            f'The RESTORE noise sidecar must contain a JSON object. Check {noise_map_json}.'
        )

    denoiser = metadata.get('DenoisingMethod')
    if metadata.get('Quantity') != 'sigma' or denoiser not in (
        'dwidenoise',
        'dwidenoise2',
        'svht',
    ):
        raise ValueError(
            'RESTORE requires Quantity "sigma" from dwidenoise, dwidenoise2, or svht. '
            f'Check {noise_map_json} for the noise quantity and denoising method.'
        )

    noise_img = nb.load(noise_map)
    if len(noise_img.shape) != 3:
        raise ValueError(
            f'RESTORE requires one 3D noise map per DWI. {noise_map} has '
            f'shape {noise_img.shape}. Run QSIPrep with --separate-all-dwis to produce '
            'separate outputs for each series.'
        )
    if noise_img.shape != dwi_img.shape[:3] or not np.allclose(
        noise_img.affine, dwi_img.affine, rtol=0, atol=1e-4
    ):
        raise ValueError(f'The RESTORE noise map must be on the same grid as {dwi_file}.')

    return noise_img, denoiser


def check_voxelwise_bmat(dwi_file, bmat_file, graddev=False):
    """Check voxelwise b-matrices against the DWI grid without reading voxel data.

    TORTOISE reads a gradient deviation tensor as 9 volumes and voxelwise
    b-matrices as 6 volumes per DWI volume, on the grid of the DWI.
    """
    dwi_img = nb.load(dwi_file)
    bmat_img = nb.load(bmat_file)
    n_dwi_vols = dwi_img.shape[3] if len(dwi_img.shape) > 3 else 1
    if graddev:
        kind, n_vols, rule = 'gradient deviation tensor', 9, '9 volumes'
    else:
        kind, n_vols, rule = 'voxelwise b-matrix image', 6 * n_dwi_vols, '6 per DWI volume'

    expected_shape = (*dwi_img.shape[:3], n_vols)
    if bmat_img.shape != expected_shape:
        raise ValueError(
            f'The {kind} {bmat_file} has shape {bmat_img.shape}. TORTOISE needs shape '
            f'{expected_shape} ({rule}) for {dwi_file}.'
        )

    if not np.allclose(bmat_img.affine, dwi_img.affine, rtol=0, atol=1e-4):
        raise ValueError(f'The {kind} {bmat_file} must be on the same grid as {dwi_file}.')


class TORTOISEInputSpec(CommandLineInputSpec):
    num_threads = traits.Int(desc='number of OMP threads')


class TORTOISECommandLine(CommandLine):
    """Support for TORTOISE commands that utilize OpenMP
    Sets the environment variable 'OMP_NUM_THREADS' to the number
    of threads specified by the input num_threads.
    """

    input_spec = TORTOISEInputSpec
    _num_threads = None

    def __init__(self, **inputs):
        super().__init__(**inputs)
        self.inputs.on_trait_change(self._num_threads_update, 'num_threads')
        if not self._num_threads:
            self._num_threads = os.environ.get('OMP_NUM_THREADS', None)
            if not self._num_threads:
                self._num_threads = os.environ.get('NSLOTS', None)
        if not isdefined(self.inputs.num_threads) and self._num_threads:
            self.inputs.num_threads = int(self._num_threads)
        self._num_threads_update()

    def _num_threads_update(self):
        if self.inputs.num_threads:
            self.inputs.environ.update({'OMP_NUM_THREADS': str(self.inputs.num_threads)})

    def run(self, **inputs):
        if 'num_threads' in inputs:
            self.inputs.num_threads = inputs['num_threads']
        self._num_threads_update()
        return super().run(**inputs)


class _TORTOISEConvertInputSpec(BaseInterfaceInputSpec):
    bval_file = File(exists=True, mandatory=True, copyfile=True)
    bvec_file = File(exists=True, mandatory=True, copyfile=True)
    dwi_file = File(exists=True, mandatory=True)
    mask_file = File(exists=True, mandatory=True)
    prepare_restore = traits.Bool(False, usedefault=True, desc='Prepare a noise map for RESTORE')
    noise_map = File(exists=True, desc='QSIPrep noise standard deviation map on the DWI grid')
    noise_map_json = File(exists=True, desc='JSON sidecar for the QSIPrep noise map')


class _TORTOISEConvertOutputSpec(TraitedSpec):
    dwi_file = File(exists=True)
    mask_file = File(exists=True)
    bmtxt_file = File(exists=True)
    noise_file = File(exists=True, desc='3D float32 noise map named for TORTOISE EstimateTensor')


class TORTOISEConvert(SimpleInterface):
    input_spec = _TORTOISEConvertInputSpec
    output_spec = _TORTOISEConvertOutputSpec

    def _run_interface(self, runtime):
        """Convert gzipped niftis and bval/bvec into TORTOISE format."""
        dwi_file = fname_presuffix(
            self.inputs.dwi_file, newpath=runtime.cwd, use_ext=False, suffix='.nii'
        )
        mask_file = fname_presuffix(
            self.inputs.mask_file, newpath=runtime.cwd, use_ext=False, suffix='.nii'
        )
        dwi_img = nim.load_img(self.inputs.dwi_file, dtype='float32')
        mask_img = nim.load_img(self.inputs.mask_file, dtype='float32')

        if self.inputs.prepare_restore:
            noise_img = self._load_restore_noise(dwi_img, mask_img)
            noise_file = fname_presuffix(dwi_file, use_ext=False, suffix='_noise.nii')
            noise_img.to_filename(noise_file)
            self._results['noise_file'] = noise_file

        dwi_img.set_data_dtype('float32')
        dwi_img.to_filename(dwi_file)
        mask_img.set_data_dtype('float32')
        mask_img.to_filename(mask_file)

        self._results['dwi_file'] = dwi_file
        self._results['mask_file'] = mask_file
        self._results['bmtxt_file'] = make_bmat_file(self.inputs.bval_file, self.inputs.bvec_file)

        return runtime

    def _load_restore_noise(self, dwi_img, mask_img):
        """Validate the QSIPrep noise estimate before staging it for RESTORE."""
        source = self.inputs.dwi_file
        if not isdefined(self.inputs.noise_map):
            # Ingress leaves the noise-map inputs undefined when several files match.
            find_qsiprep_noise_map(source, reject_ambiguous=True)

        noise_img, denoiser = check_restore_noise_map(
            source, dwi_img, self.inputs.noise_map, self.inputs.noise_map_json
        )
        noise_img = nim.load_img(noise_img, dtype='float32')
        if mask_img.shape != dwi_img.shape[:3] or not np.allclose(
            mask_img.affine, dwi_img.affine, rtol=0, atol=1e-4
        ):
            raise ValueError(f'The RESTORE brain mask must be on the same grid as {source}.')

        # TORTOISE substitutes the in-mask median when a voxel's sigma is below one third of it.
        noise_in_mask = np.asanyarray(noise_img.dataobj)[np.asanyarray(mask_img.dataobj) > 0]
        if (
            not noise_in_mask.size
            or not np.isfinite(noise_in_mask).all()
            or np.any(noise_in_mask < 0)
            or np.median(noise_in_mask) <= 0
        ):
            raise ValueError(
                'RESTORE requires finite, nonnegative noise standard deviations with a positive '
                f'median within the brain mask. Check {self.inputs.noise_map} and its mask.'
            )

        LOGGER.warning(
            'RESTORE is using the QSIPrep %s noise map for %s. The map estimates source '
            'noise on the preprocessed DWI grid. Interpolation changes noise in the fitted '
            'data and can affect outlier rejection.',
            denoiser,
            source,
        )
        noise_img.set_data_dtype('float32')
        return noise_img


class TORTOISEReconCommandLine(TORTOISECommandLine):
    _link_me = ['bmtxt_file']

    # Most TORTOISE commandline programs don't offer an option for
    # what the output file should be called. The input file
    def _list_outputs(self):
        # If this is a special case where in_file is not defined and
        # there is no _suffix_map, do the normal version
        if not hasattr(self.inputs, 'in_file'):
            raise Exception('TORTOISEReconCommandLine requires an in_file')

        outputs = self.output_spec().get()
        if not self._suffix_map:
            raise Exception('Compute classes need to have a _suffix_map')

        for trait_name, suffix in self._suffix_map.items():
            new_fname = op.basename(self.inputs.in_file.replace('.nii', suffix + '.nii'))
            if op.exists(new_fname):
                outputs[trait_name] = op.abspath(new_fname)
        return outputs

    def _format_arg(self, name, spec, value):
        if not hasattr(self, '_link_me'):
            raise Exception
        if name in self._link_me:
            return ''
        return super()._format_arg(name, spec, value)


class _TORTOISEEstimatorInputSpec(TORTOISEInputSpec):
    in_file = File(
        exists=False,
        mandatory=True,
        argstr='--input %s',
        desc='Full path to the input NIFTI DWI',
        copyfile=False,
    )
    bmtxt_file = File(
        exists=True, mandatory=True, desc='Full path to the input bmtxt file', copyfile=False
    )
    # This is an example of a trait where we won't know if it's used until runtime
    mask = File(exists=True, argstr='--mask %s', desc='Full path to the mask NIFTI image')
    bval_cutoff = traits.CInt(
        argstr='--bval_cutoff %d',
        desc='Maximum b-value volumes to use for tensor fitting. (Default: use all volumes)',
        doc=ConditionalDoc(
            'A maximum b-value cutoff of b={value} was used.',
            if_false='All b-values were used for tensor fitting.',
        ),
    )
    inclusion_file = File(exists=True, argstr='--inclusion %s')
    voxelwise_bmat_file = File(
        exists=True,
        argstr='--use_voxelwise_bmat %d',
        copyfile=False,
        desc=(
            'Voxelwise b-matrices for gradient nonlinearity correction on the grid of the '
            'input DWI, staged as <input stem>_vbmat.nii (6 volumes per DWI volume) or as a '
            'gradient deviation tensor named <input stem>_graddev.nii (9 volumes). TORTOISE '
            'reads it by file name from beside the input DWI and prefers the graddev file '
            'when both exist.'
        ),
    )


class _TORTOISEEstimatorCommandLine(TORTOISEReconCommandLine):
    """Check and flag the voxelwise b-matrices that TORTOISE estimators find by file name."""

    def _run_interface(self, runtime):
        if isdefined(self.inputs.voxelwise_bmat_file):
            # TORTOISE reads the first of these that exists and, if neither does,
            # fits without voxelwise b-matrices and only prints a message.
            candidates = [
                fname_presuffix(self.inputs.in_file, use_ext=False, suffix=suffix)
                for suffix in ('_graddev.nii', '_vbmat.nii')
            ]
            read_by_tortoise = next((path for path in candidates if op.isfile(path)), None)
            if read_by_tortoise is None or not op.samefile(
                read_by_tortoise, self.inputs.voxelwise_bmat_file
            ):
                raise ValueError(
                    f'TORTOISE reads voxelwise b-matrices from {candidates[0]} or, if that is '
                    f'absent, from {candidates[1]}. It would not read '
                    f'{self.inputs.voxelwise_bmat_file}: name the file to match the input DWI.'
                )

            check_voxelwise_bmat(
                self.inputs.in_file,
                read_by_tortoise,
                graddev=read_by_tortoise == candidates[0],
            )

        return super()._run_interface(runtime)

    def _format_arg(self, name, spec, value):
        if name == 'voxelwise_bmat_file':
            # The file is staged by name; the flag only switches its use on.
            return spec.argstr % 1
        return super()._format_arg(name, spec, value)


class _EstimateTensorInputSpec(_TORTOISEEstimatorInputSpec):
    reg_mode = traits.Enum(
        'WLLS',
        'NLLS',
        'RESTORE',
        'DIAG',
        'N2',
        'NT2',
        argstr='--reg_mode %s',
        usedefault=True,
        desc='Regression mode. WLLS: Weighted linear least squares, '
        'NLLS: Nonlinear least squares, '
        'RESTORE: Robust NLLS, '
        'DIAG: Diagonal Only NLLS, '
        'N2: Full diffusion tensor + free water NLLS, '
        'NT2: One full parenchymal diffusion tensor + one full flow tensor',
        doc=ConditionalDoc('Tensor fitting used the {value} regression mode.'),
    )
    free_water_diffusivity = traits.CInt(
        default_value=3000,
        argstr='--free_water_diffusivity %d',
        desc='Free water diffusivity in (mu m)^2/s for N2 fitting.',
        doc=ConditionalDoc(
            'Free water diffusivity was set to {value} (mu m)^2/s.',
            if_false='Free water diffusivity was set to the TORTOISE default of 3000 (mu m)^2/s.',
        ),
    )
    write_cs = traits.Bool(
        default_value=True,
        usedefault=True,
        argstr='--write_CS %d',
        desc='Write the chi-squared image for nonlinear fitting modes',
    )
    noise_file = File(
        exists=True,
        copyfile=False,
        desc='3D noise standard deviation image staged as <input stem>_noise.nii for RESTORE',
    )


class _EstimateTensorOutputSpec(TraitedSpec):
    dt_file = File(exists=True)
    am_file = File(exists=True)
    cs_file = File(exists=True)


class EstimateTensor(_TORTOISEEstimatorCommandLine):
    input_spec = _EstimateTensorInputSpec
    output_spec = _EstimateTensorOutputSpec
    _cmd = 'EstimateTensor'

    @property
    def _suffix_map(self):
        if self.inputs.reg_mode != 'RESTORE':
            return {'dt_file': '_L1_DT', 'am_file': '_L1_AM'}

        suffixes = {'dt_file': '_R1_DT', 'am_file': '_R1_AM'}
        if self.inputs.write_cs:
            suffixes['cs_file'] = '_R1_CS'
        return suffixes

    def _run_interface(self, runtime):
        if self.inputs.reg_mode == 'RESTORE':
            if not (isdefined(self.inputs.mask) and isdefined(self.inputs.noise_file)):
                raise ValueError(
                    'RESTORE requires a brain mask and a noise standard deviation map.'
                )
            # Nipype stages this input alongside the DWI, where TORTOISE looks for it.
            expected = fname_presuffix(self.inputs.in_file, use_ext=False, suffix='_noise.nii')
            if not op.isfile(expected) or not op.samefile(expected, self.inputs.noise_file):
                raise ValueError(
                    f'RESTORE requires the noise standard deviation map at {expected}.'
                )
        return super()._run_interface(runtime)

    def _format_arg(self, name, spec, value):
        if name == 'write_cs' and self.inputs.reg_mode == 'WLLS':
            return None
        return super()._format_arg(name, spec, value)


class _TensorMapInputSpec(TORTOISEInputSpec):
    in_file = File(exists=True, mandatory=True, argstr='%s', position=1, copyfile=True)
    am_file = File(exists=True, copyfile=False)


class _TensorMapCmdline(TORTOISEReconCommandLine):
    _link_me = ['am_file']


class _ComputeFAMapInputSpec(_TensorMapInputSpec):
    filter_outliers = traits.Bool(
        True,
        usedefault=True,
        argstr='%d',
        position=2,
        doc=ConditionalDoc(
            'When calculating FA, negative eigenvalues were replaced with '
            'best estimate positive values. Affected voxels had their '
            'FA set to the median FA value of spatial neighbors. This imputation '
            'was not performed when calculating other tensor maps.'
        ),
    )


class _ComputeFAMapOutputSpec(TraitedSpec):
    fa_file = File(exists=True)


class ComputeFAMap(_TensorMapCmdline):
    input_spec = _ComputeFAMapInputSpec
    output_spec = _ComputeFAMapOutputSpec
    _cmd = 'ComputeFAMap'
    _suffix_map = {'fa_file': '_FA'}


class _ComputeRDMapOutputSpec(TraitedSpec):
    rd_file = File(exists=True)


class ComputeRDMap(_TensorMapCmdline):
    input_spec = _TensorMapInputSpec
    output_spec = _ComputeRDMapOutputSpec
    _cmd = 'ComputeRDMap'
    _suffix_map = {'rd_file': '_RD'}


class _ComputeADMapOutputSpec(TraitedSpec):
    ad_file = File(exists=True)


class ComputeADMap(_TensorMapCmdline):
    input_spec = _TensorMapInputSpec
    output_spec = _ComputeADMapOutputSpec
    _cmd = 'ComputeADMap'
    _suffix_map = {'ad_file': '_AD'}


class _ComputeLIMapOutputSpec(TraitedSpec):
    li_file = File(exists=True)


class ComputeLIMap(_TensorMapCmdline):
    input_spec = _TensorMapInputSpec
    output_spec = _ComputeLIMapOutputSpec
    _cmd = 'ComputeLIMap'
    _suffix_map = {'li_file': '_LI'}


class _ComputeDECMapInputSpec(TORTOISEInputSpec):
    in_file = File(
        exists=True,
        mandatory=True,
        argstr='--input_tensor %s',
        copyfile=True,
        desc='Full path to the input tensor NIFTI image.',
    )
    am_file = File(exists=True, copyfile=False)
    use_fa = traits.Bool(
        argstr='--useFA %d',
        desc='Use FA instead of lattice index.',
    )


class _ComputeDECMapOutputSpec(TraitedSpec):
    dec_file = File(exists=True)


class ComputeDECMap(_TensorMapCmdline):
    input_spec = _ComputeDECMapInputSpec
    output_spec = _ComputeDECMapOutputSpec
    _cmd = 'ComputeDECMap'
    _suffix_map = {'dec_file': '_DEC'}


class _ComputeEigVecImageInputSpec(TORTOISEInputSpec):
    in_file = File(
        exists=True,
        mandatory=True,
        argstr='%s',
        position=1,
        copyfile=True,
        desc='Full path to the input tensor NIFTI image.',
    )


class _ComputeEigVecImageOutputSpec(TraitedSpec):
    evec_file = File(exists=True)
    eval_file = File(exists=True)


class ComputeEigVecImage(TORTOISEReconCommandLine):
    input_spec = _ComputeEigVecImageInputSpec
    output_spec = _ComputeEigVecImageOutputSpec
    _cmd = 'ComputeEigVecImage'
    _suffix_map = {'evec_file': '_EVEC', 'eval_file': '_EVAL'}
    _link_me = []


class _EstimateMAPMRIInputSpec(_TORTOISEEstimatorInputSpec):
    dt_file = File(
        exists=True, argstr='--dti %s', requires=['a0_file'], desc='DTI image computed externally'
    )
    a0_file = File(exists=True, argstr='--A0 %s', desc='A0 image computed externally')
    map_order = traits.Int(
        default_value=4,
        usedefault=True,
        argstr='--map_order %d',
        desc='MAPMRI order',
        recon_spec_accessible=True,
        doc=ConditionalDoc('MAPMRI order was set to {value}.'),
    )
    big_delta = traits.CFloat(
        argstr='--big_delta %.7f',
        desc='Big Delta in seconds',
        recon_spec_accessible=True,
    )
    small_delta = traits.CFloat(
        argstr='--small_delta %.7f',
        desc='Small Delta in seconds',
        recon_spec_accessible=True,
    )


class _EstimateMAPMRIOutputSpec(TraitedSpec):
    coeffs_file = File(exists=True)
    uvec_file = File(exists=True)


class EstimateMAPMRI(_TORTOISEEstimatorCommandLine):
    input_spec = _EstimateMAPMRIInputSpec
    output_spec = _EstimateMAPMRIOutputSpec
    _cmd = 'EstimateMAPMRI'
    _suffix_map = {'coeffs_file': '_mapmri', 'uvec_file': '_uvec'}


class _ComputeMAPMRIInputSpec(TORTOISEInputSpec):
    in_file = File(
        exists=True,
        mandatory=True,
        argstr='%s',
        position=1,
        desc='_mapmri.nii file',
        copyfile=False,
    )
    uvec_file = File(exists=True, mandatory=True, argstr='%s', position=2, copyfile=False)


class _ComputeMAPMRI_PAOutputSpec(TraitedSpec):
    pa_file = File(exists=True)
    path_file = File(exists=True)


class ComputeMAPMRI_PA(TORTOISEReconCommandLine):
    input_spec = _ComputeMAPMRIInputSpec
    output_spec = _ComputeMAPMRI_PAOutputSpec
    _cmd = 'ComputeMAPMRI_PA'
    _suffix_map = {'pa_file': '_PA', 'path_file': '_PAth'}


class _ComputeMAPMRI_RTOPOutputSpec(TraitedSpec):
    rtop_file = File(exists=True)
    rtap_file = File(exists=True)
    rtpp_file = File(exists=True)


class ComputeMAPMRI_RTOP(TORTOISEReconCommandLine):
    input_spec = _ComputeMAPMRIInputSpec
    output_spec = _ComputeMAPMRI_RTOPOutputSpec
    _cmd = 'ComputeMAPMRI_RTOP'
    _suffix_map = {'rtap_file': '_RTAP', 'rtop_file': '_RTOP', 'rtpp_file': '_RTPP'}


class _ComputeMAPMRI_NGOutputSpec(TraitedSpec):
    ng_file = File(exists=True)
    ngpar_file = File(exists=True)
    ngperp_file = File(exists=True)


class ComputeMAPMRI_NG(TORTOISEReconCommandLine):
    input_spec = _ComputeMAPMRIInputSpec
    output_spec = _ComputeMAPMRI_NGOutputSpec
    _cmd = 'ComputeMAPMRI_NG'
    _suffix_map = {'ng_file': '_NG', 'ngpar_file': '_NGpar', 'ngperp_file': '_NGperp'}


def make_bmat_file(bvals, bvecs):
    pout = subprocess.run(
        ['FSLBVecsToTORTOISEBmatrix', op.abspath(bvals), op.abspath(bvecs)], check=False
    )
    print(pout)
    return bvals.replace('bval', 'bmtxt')


class _ComputeMDMapInputSpec(BaseInterfaceInputSpec):
    ad = File(exists=True, mandatory=True)
    rd = File(exists=True, mandatory=True)


class _ComputeMDMapOutputSpec(TraitedSpec):
    md = File(exists=True)
    md_metadata = traits.Dict(desc='Metadata for the md file.')


class ComputeMDMap(SimpleInterface):
    input_spec = _ComputeMDMapInputSpec
    output_spec = _ComputeMDMapOutputSpec

    def _run_interface(self, runtime):
        """Compute the MD from the AD and RD."""
        from nilearn import image

        md_img = image.math_img(
            '(ad + (2 * rd)) / 3',
            ad=self.inputs.ad,
            rd=self.inputs.rd,
        )
        md_file = fname_presuffix(
            self.inputs.ad,
            suffix='_MD',
            newpath=runtime.cwd,
            use_ext=True,
        )
        md_img.to_filename(md_file)
        self._results['md'] = md_file
        self._results['md_metadata'] = {}
        return runtime
