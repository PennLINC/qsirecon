# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""
Interfaces for TractSeg
~~~~~~~~~~~~~~~~~~~~~~~

TractSeg segments white matter bundles from fiber orientation peaks with
pretrained convolutional neural networks (Wasserthal et al., 2018).
It also predicts tract orientation maps (TOMs) and tracks each bundle on them
(Wasserthal et al., 2019).
"""

import contextlib
import importlib
import multiprocessing
import os
import os.path as op
from importlib.metadata import version

import nibabel as nb
import numpy as np
from nipype import logging
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)

LOGGER = logging.getLogger('nipype.interface')

# The output types of TractSeg's networks that QSIRecon supports: bundles, bundle ends and tract
# orientation maps (TOMs). Density map regression is not supported.
OUTPUT_TYPES = ('tract_segmentation', 'endings_segmentation', 'TOM')
# TractSeg predicts the TOMs of its 72 bundles with four networks of 18 bundles each
TOM_PARTS = ('Part1', 'Part2', 'Part3', 'Part4')
# Each TOM has three volumes per bundle: the x, y and z components of one direction
TOM_VOLUMES_PER_BUNDLE = 3
TRACT_DEFINITIONS = ('TractQuerier+', 'xtract')
# TractSeg's peak inputs are MRtrix CSD peaks: three peaks per voxel, three values per peak.
N_PEAK_VOLUMES = 9
# TractSeg only flips voxel axes, so an oblique image reaches its networks still rotated.
# They were trained with rotations of up to 0.4 rad (DAUG_ROTATE_ANGLE in TractSeg's configs).
MAX_OBLIQUITY = 0.4

# Defaults of TractSeg's own command-line tool (bin/TractSeg in TractSeg 2.10), which differ
# from the defaults of tractseg.python_api.run_tractseg.
TRACTSEG_CLI_DEFAULTS = {
    'threshold': 0.5,
    'blob_size_thr': 25,
    'bundle_specific_postprocessing': True,
    'postprocess': True,
    'single_orientation': False,
    'inference_batch_size': 1,
}
# Settings of TractSeg's command-line tools for TOMs (bin/TractSeg) and tracking (bin/Tracking)
TOM_DILATION = 1
TRACKING_SETTINGS = {
    'smooth': 5,
    'compress': 0.1,
    'tracking_uncertainties': None,
    'dilation': 0,
    'next_step_displacement_std': 0.15,
}


def get_tractseg_bundle_names(output_type, tract_definition):
    """Return the names of the volumes in TractSeg's output, in order.

    For ``endings_segmentation`` there are two volumes per bundle, ``<bundle>_b`` and
    ``<bundle>_e``, one for each end of the bundle.
    For ``TOM`` there are three volumes per bundle (see ``TOM_VOLUMES_PER_BUNDLE``),
    in the order of the bundles of ``tract_segmentation``.
    """
    from tractseg.data import dataset_specific_utils
    from tractseg.libs import exp_utils
    from tractseg.libs.system_config import get_config_name

    if output_type == 'TOM':
        # QSIRecon writes the TOMs in the order of the bundle masks, not of TractSeg's TOM networks
        output_type = 'tract_segmentation'

    config_name = get_config_name('peaks', output_type, tract_definition=tract_definition)
    module = importlib.import_module(f'tractseg.experiments.pretrained_models.{config_name}')
    tractseg_config = exp_utils.get_correct_labels_type(module.Config())
    # The first name is the background class
    return list(dataset_specific_utils.get_bundle_names(tractseg_config.CLASSES)[1:])


def _predict_mean_of_3_directions(
    Config,
    model,
    subject=None,
    data=None,
    scale_to_world_shape=True,
    only_prediction=False,
    batch_size=1,
):
    """Predict along all three slicing directions with a running sum of the probabilities.

    This replaces ``tractseg.libs.direction_merger.get_seg_single_img_3_directions``.
    That function keeps the probabilities of all three directions and stacks them into a
    fourth array of the same size, which ``mean_fusion`` then averages.
    With 144 bundle ends that takes about 13 GB of memory.
    Here the sum is accumulated in the order of prediction and divided by three, which is
    bit-identical to the mean of the stacked array.
    The mean is returned with a trailing axis of length one, so ``mean_fusion``'s mean
    over that axis leaves it unchanged.
    """
    from tractseg.data.data_loader_inference import DataLoaderInference
    from tractseg.libs import trainer

    probs_sum = None
    for direction in ('x', 'y', 'z'):
        Config.SLICE_DIRECTION = direction
        if subject:
            data_loader = DataLoaderInference(Config, subject=subject)
        else:
            data_loader = DataLoaderInference(Config, data=data)

        probs, _ = trainer.predict_img(
            Config,
            model,
            data_loader,
            probs=True,
            scale_to_world_shape=scale_to_world_shape,
            only_prediction=only_prediction,
            batch_size=batch_size,
        )
        if probs_sum is None:
            probs_sum = probs
        else:
            probs_sum += probs

        del probs

    probs_sum /= 3
    return probs_sum[..., None], None


def _mask_and_normalize_peaks_in_place(peaks, tract_seg_path, bundles, dilation, nr_cpus=-1):
    """Mask each bundle's TOM by its dilated bundle mask and scale it to unit length.

    This replaces ``tractseg.libs.peak_utils.mask_and_normalize_peaks``, which processes the
    bundles in parallel and then stacks, transposes and reshapes the results,
    making three more copies of the TOMs (about 6 GB for 18 bundles on a 1.25 mm grid).
    Here each bundle is processed in place, one at a time, with the same operations,
    so the result is bit-identical. ``nr_cpus`` is ignored.
    """
    from scipy.ndimage import binary_dilation
    from tractseg.libs import img_utils, peak_utils

    for idx, bundle in enumerate(bundles):
        img = nb.load(op.join(tract_seg_path, f'{bundle}.nii.gz'))
        mask, _ = img_utils.flip_axis_to_match_MNI_space(img.get_fdata(), img.affine)
        mask = binary_dilation(mask, iterations=dilation).astype(np.uint8)
        bundle_peaks = peaks[..., idx * 3 : idx * 3 + 3]
        bundle_peaks[mask == 0] = 0
        peaks[..., idx * 3 : idx * 3 + 3] = peak_utils.normalize_peak_to_unit_length(bundle_peaks)

    return peaks


def _tom_part_bundle_names(part):
    """Return the bundles of one of TractSeg's TOM networks, in the order it predicts them."""
    from tractseg.data import dataset_specific_utils

    return list(dataset_specific_utils.get_bundle_names(f'All_{part}')[1:])


@contextlib.contextmanager
def _patch_tractseg():
    """Change how TractSeg runs, without changing its results.

    - ``tractseg.libs.direction_merger.get_seg_single_img_3_directions`` is replaced with
      ``_predict_mean_of_3_directions``, which halves the peak memory of the segmentations.
    - ``tractseg.libs.peak_utils.mask_and_normalize_peaks`` is replaced with
      ``_mask_and_normalize_peaks_in_place``, which avoids three copies of the TOMs.
    - TractSeg 2.10 loads the TOM weights from ``SystemConfig.TRACT_SEG_HOME`` (always
      ``~/.tractseg``), but downloads them to, and loads every other network's weights from,
      ``SystemConfig.WEIGHTS_DIR`` (``$TRACTSEG_WEIGHTS_DIR``). ``TRACT_SEG_HOME`` is pointed at
      ``WEIGHTS_DIR`` so that TOMs use the weights cached in the image whatever ``HOME`` is.
      TractSeg uses ``TRACT_SEG_HOME`` for nothing else.
    """
    from tractseg.libs import direction_merger, peak_utils
    from tractseg.libs.system_config import SystemConfig

    original_predict = direction_merger.get_seg_single_img_3_directions
    original_mask = peak_utils.mask_and_normalize_peaks
    original_home = SystemConfig.TRACT_SEG_HOME
    direction_merger.get_seg_single_img_3_directions = _predict_mean_of_3_directions
    peak_utils.mask_and_normalize_peaks = _mask_and_normalize_peaks_in_place
    SystemConfig.TRACT_SEG_HOME = SystemConfig.WEIGHTS_DIR
    try:
        yield
    finally:
        direction_merger.get_seg_single_img_3_directions = original_predict
        peak_utils.mask_and_normalize_peaks = original_mask
        SystemConfig.TRACT_SEG_HOME = original_home


@contextlib.contextmanager
def _fork_tractseg_pools():
    """Make TractSeg's tracking start its worker processes by forking.

    TractSeg's tracking and streamline compression hand their data to the workers of a
    ``multiprocessing.Pool`` through module-level globals, which only fork-started workers
    inherit. QSIRecon makes ``forkserver`` the default start method, so the two modules get a
    fork context in place of the ``multiprocessing`` module while tracking runs.
    """
    from tractseg.libs import fiber_utils, tractseg_prob_tracking

    modules = (fiber_utils, tractseg_prob_tracking)
    fork_context = multiprocessing.get_context('fork')
    for module in modules:
        module.multiprocessing = fork_context

    try:
        yield
    finally:
        for module in modules:
            module.multiprocessing = multiprocessing


def get_mni_flip(affine, shape):
    """Return the voxel axes to flip to match MNI space, and the affine after flipping them.

    TractSeg flips the axes whose affine diagonal has the wrong sign (as in
    ``tractseg.libs.img_utils.get_flip_axis_to_match_MNI_space``).
    Its own ``flip_affine`` assumes the affine has no rotation, so the affine is flipped here:
    each flipped axis's column is negated, and the origin moves to that axis's last voxel.
    """
    from tractseg.libs import img_utils

    flip_axes = img_utils.get_flip_axis_to_match_MNI_space(affine)
    flipped_affine = np.array(affine, dtype=float)
    for axis in flip_axes:
        index = 'xyz'.index(axis)
        flipped_affine[:3, 3] += flipped_affine[:3, index] * (shape[index] - 1)
        flipped_affine[:3, index] *= -1

    return flip_axes, flipped_affine


def _flip_voxels(data, flip_axes):
    for axis in flip_axes:
        data = np.flip(data, axis='xyz'.index(axis))

    return data


def check_peaks_image(img):
    """Make sure TractSeg can use a peaks image.

    TractSeg flips voxel axes to match the orientation of MNI space, which only works for images
    whose voxel axes run left-right, posterior-anterior and inferior-superior (in either
    direction), as QSIPrep's outputs do. With those axes, every axis is less than 45 degrees
    oblique, so the signs of the affine's diagonal, which TractSeg's flip uses, are right.
    Larger rotations than TractSeg was trained on are rejected.
    """
    if img.ndim != 4 or img.shape[3] != N_PEAK_VOLUMES:
        raise ValueError(
            f'TractSeg needs a 4D peaks image with {N_PEAK_VOLUMES} volumes '
            f'(three peaks per voxel), but got an image with shape {img.shape}.'
        )

    axcodes = nb.aff2axcodes(img.affine)
    expected = (('L', 'R'), ('P', 'A'), ('I', 'S'))
    if not all(code in pair for code, pair in zip(axcodes, expected, strict=True)):
        raise ValueError(
            'TractSeg needs voxel axes that run left-right, posterior-anterior and '
            f'inferior-superior, but the peaks image is oriented {"".join(axcodes)}.'
        )

    obliquity = float(np.max(nb.affines.obliquity(img.affine)))
    if obliquity > MAX_OBLIQUITY:
        raise ValueError(
            f'The peaks image is {np.degrees(obliquity):.0f} degrees oblique. TractSeg was '
            f'trained on images rotated by at most {np.degrees(MAX_OBLIQUITY):.0f} degrees; '
            'resample the data to a grid aligned with its anatomical axes first.'
        )


class _TractSegInputSpec(BaseInterfaceInputSpec):
    peaks_file = File(
        exists=True,
        mandatory=True,
        desc='MRtrix CSD peaks (4D, 9 volumes), with directions in world coordinates',
    )
    output_type = traits.Enum(*OUTPUT_TYPES, usedefault=True, desc='what TractSeg predicts')
    tract_definition = traits.Enum(
        *TRACT_DEFINITIONS,
        usedefault=True,
        desc='bundle definitions the model was trained on',
    )
    get_probabilities = traits.Bool(
        False,
        usedefault=True,
        desc='write probability maps instead of binary masks (without postprocessing)',
    )
    tract_segmentation_file = File(
        exists=True,
        desc=(
            'binary bundle masks from TractSeg (tract_segmentation, TractQuerier+), on the grid '
            'of peaks_file. Needed for TOM, which is zero outside each (dilated) bundle mask.'
        ),
    )
    nr_cpus = traits.Int(1, usedefault=True, desc='number of CPU threads for PyTorch')


class _TractSegOutputSpec(TraitedSpec):
    out_file = File(
        exists=True,
        desc=(
            '4D image with one volume per bundle (or bundle end), '
            'or three volumes per bundle for TOM'
        ),
    )
    bundle_names = traits.List(traits.Str, desc='names of the bundles in out_file, in order')
    metadata = traits.Dict(desc='sidecar metadata for out_file')


class TractSeg(SimpleInterface):
    """Segment white matter bundles (or their ends), or predict their TOMs, with TractSeg.

    This does what TractSeg's command-line tool does for peak inputs with the
    ``--single_output_file`` option and its default settings, but in Python,
    so that errors are raised rather than printed.
    """

    input_spec = _TractSegInputSpec
    output_spec = _TractSegOutputSpec

    def _run_interface(self, runtime):
        output_type = self.inputs.output_type
        tract_definition = self.inputs.tract_definition
        if output_type != 'tract_segmentation' and tract_definition != 'TractQuerier+':
            raise ValueError(
                f'TractSeg only predicts {output_type} for the TractQuerier+ bundles.'
            )

        if output_type == 'TOM' and self.inputs.get_probabilities:
            raise ValueError('TOMs have no probability maps.')

        img = nb.load(self.inputs.peaks_file)
        check_peaks_image(img)
        data = np.asanyarray(img.dataobj, dtype=np.float32)

        # TractSeg's networks expect the voxel axes of MNI space. The peak directions are in world
        # coordinates, so flipping the voxel order is enough, as in TractSeg's own tool.
        # The TOMs it predicts are in world coordinates too.
        flip_axes, _ = get_mni_flip(img.affine, img.shape)
        if flip_axes:
            LOGGER.info('Flipping axes %s to match MNI space for TractSeg.', flip_axes)

        data = _flip_voxels(data, flip_axes)
        with _patch_tractseg():
            if output_type == 'TOM':
                seg = self._predict_toms(data, img, flip_axes, runtime)
            else:
                seg = _flip_voxels(self._segment(data), flip_axes)

        bundle_names = get_tractseg_bundle_names(output_type, tract_definition)
        volumes_per_bundle = TOM_VOLUMES_PER_BUNDLE if output_type == 'TOM' else 1
        if seg.shape[3] != volumes_per_bundle * len(bundle_names):
            raise RuntimeError(
                f'TractSeg returned {seg.shape[3]} volumes for {len(bundle_names)} bundles.'
            )

        dtype = np.uint8
        if self.inputs.get_probabilities or output_type == 'TOM':
            dtype = np.float32

        out_img = nb.Nifti1Image(np.ascontiguousarray(seg, dtype=dtype), img.affine, img.header)
        out_img.header.set_data_dtype(dtype)
        out_img.header.set_intent('none')
        out_file = op.join(runtime.cwd, f'{output_type}.nii.gz')
        out_img.to_filename(out_file)

        self._results['out_file'] = out_file
        self._results['bundle_names'] = bundle_names
        metadata = {
            'BundleNames': bundle_names,
            'TractSegOutputType': output_type,
            'TractDefinition': tract_definition,
            'Software': 'TractSeg',
            'SoftwareVersion': version('TractSeg'),
        }
        if output_type == 'TOM':
            metadata['Description'] = (
                'Tract orientation maps: for each bundle in BundleNames, three volumes with the '
                'x, y and z components (in world coordinates) of the unit direction of the bundle '
                'in each voxel of its dilated bundle mask, and zero elsewhere.'
            )
        else:
            metadata['Probabilities'] = self.inputs.get_probabilities

        self._results['metadata'] = metadata
        return runtime

    def _segment(self, data):
        # TractSeg imports PyTorch, so import it only when it runs
        from tractseg.python_api import run_tractseg

        return run_tractseg(
            data,
            self.inputs.output_type,
            get_probs=self.inputs.get_probabilities,
            nr_cpus=self.inputs.nr_cpus,
            tract_definition=self.inputs.tract_definition,
            input_type='peaks',
            **TRACTSEG_CLI_DEFAULTS,
        )

    def _predict_toms(self, data, img, flip_axes, runtime):
        """Predict the TOMs one network at a time, as TractSeg's command-line tool does.

        The TOMs are returned in the voxel order of the peaks image, without a second copy
        of the whole array (about 4 GB on a 1.25 mm grid).
        """
        from tractseg.python_api import run_tractseg

        if not isdefined(self.inputs.tract_segmentation_file):
            raise ValueError('TOMs need the bundle masks (tract_segmentation_file).')

        # TractSeg reads each bundle's mask from its own file, in the orientation of the peaks
        seg_img = nb.load(self.inputs.tract_segmentation_file)
        bundle_names = get_tractseg_bundle_names('tract_segmentation', 'TractQuerier+')
        if seg_img.shape != (*img.shape[:3], len(bundle_names)) or not np.allclose(
            seg_img.affine, img.affine
        ):
            raise ValueError(
                'The bundle masks must have one volume per TractQuerier+ bundle, '
                'on the grid of the peaks.'
            )

        masks_dir = op.join(runtime.cwd, 'bundle_segmentations')
        os.makedirs(masks_dir, exist_ok=True)
        for idx, bundle in enumerate(bundle_names):
            mask = np.asanyarray(seg_img.dataobj[..., idx]) > 0
            nb.Nifti1Image(mask.astype(np.uint8), img.affine).to_filename(
                op.join(masks_dir, f'{bundle}.nii.gz')
            )

        # In the order of the bundle masks, not of TractSeg's networks
        toms = np.zeros((*img.shape[:3], TOM_VOLUMES_PER_BUNDLE * len(bundle_names)), np.float32)
        for part in TOM_PARTS:
            part_toms = run_tractseg(
                data,
                'TOM',
                peak_regression_part=part,
                tract_segmentations_path=masks_dir,
                TOM_dilation=TOM_DILATION,
                nr_cpus=self.inputs.nr_cpus,
                input_type='peaks',
                **{**TRACTSEG_CLI_DEFAULTS, 'single_orientation': True},
            )
            part_toms = _flip_voxels(part_toms, flip_axes)
            for part_idx, bundle in enumerate(_tom_part_bundle_names(part)):
                idx = bundle_names.index(bundle)
                part_slice = slice(
                    TOM_VOLUMES_PER_BUNDLE * part_idx,
                    TOM_VOLUMES_PER_BUNDLE * (part_idx + 1),
                )
                toms[..., TOM_VOLUMES_PER_BUNDLE * idx : TOM_VOLUMES_PER_BUNDLE * (idx + 1)] = (
                    part_toms[..., part_slice]
                )

            del part_toms

        return toms


class _TractSegTrackingInputSpec(BaseInterfaceInputSpec):
    tom_file = File(exists=True, mandatory=True, desc='TOMs from TractSeg (TOM)')
    tract_segmentation_file = File(
        exists=True,
        mandatory=True,
        desc='binary bundle masks from TractSeg (tract_segmentation, TractQuerier+)',
    )
    endings_segmentation_file = File(
        exists=True,
        mandatory=True,
        desc='binary bundle end masks from TractSeg (endings_segmentation)',
    )
    nr_fibers = traits.Int(2000, usedefault=True, desc='number of streamlines per bundle')
    nr_cpus = traits.Int(1, usedefault=True, desc='number of tracking processes')


class _TractSegTrackingOutputSpec(TraitedSpec):
    out_files = traits.List(File(exists=True), desc='one TCK file per bundle')
    bundle_names = traits.List(traits.Str, desc='the bundle of each file in out_files')
    found_files = traits.List(
        File(exists=True),
        desc='the files of out_files with at least one streamline',
    )
    found_bundle_names = traits.List(traits.Str, desc='the bundle of each file in found_files')


class TractSegTracking(SimpleInterface):
    """Track each bundle on its TOM with TractSeg's probabilistic tracking.

    This does what TractSeg's ``Tracking`` tool does with its default settings
    (``--algorithm prob``, with streamlines filtered by the bundle masks and bundle end masks),
    but with the arrays in memory, a correct affine for oblique images,
    and a fork context for TractSeg's worker processes.
    Streamlines are in world (RAS+) coordinates. A bundle with an empty bundle mask or end mask
    gets an empty tractogram, as in TractSeg.
    The tracking is random and, like TractSeg's, not seeded.
    """

    input_spec = _TractSegTrackingInputSpec
    output_spec = _TractSegTrackingOutputSpec

    def _run_interface(self, runtime):
        from tractseg.libs import tractseg_prob_tracking

        tom_img = nb.load(self.inputs.tom_file)
        seg_img = nb.load(self.inputs.tract_segmentation_file)
        endings_img = nb.load(self.inputs.endings_segmentation_file)
        bundle_names = get_tractseg_bundle_names('tract_segmentation', 'TractQuerier+')
        n_bundles = len(bundle_names)
        expected_volumes = {
            'TOMs': (tom_img, TOM_VOLUMES_PER_BUNDLE * n_bundles),
            'bundle masks': (seg_img, n_bundles),
            'bundle end masks': (endings_img, 2 * n_bundles),
        }
        for name, (img, n_volumes) in expected_volumes.items():
            if img.shape != (*tom_img.shape[:3], n_volumes) or not np.allclose(
                img.affine, tom_img.affine
            ):
                raise ValueError(
                    f'The {name} must have {n_volumes} volumes, on the grid of the TOMs, '
                    f'but have shape {img.shape}.'
                )

        # TractSeg tracks in voxels, with a step and lengths in units of one voxel size
        zooms = np.array(tom_img.header.get_zooms()[:3])
        if not np.allclose(zooms, zooms[0], rtol=0.01):
            raise ValueError(f'TractSeg tracking needs isotropic voxels, not {zooms} mm.')

        check_peaks_image(nb.Nifti1Image(np.zeros((1, 1, 1, N_PEAK_VOLUMES)), tom_img.affine))
        flip_axes, flipped_affine = get_mni_flip(tom_img.affine, tom_img.shape)

        out_dir = op.join(runtime.cwd, 'tracking')
        os.makedirs(out_dir, exist_ok=True)
        out_files = []
        found = []
        with _fork_tractseg_pools():
            for idx, bundle in enumerate(bundle_names):
                bundle_mask = _flip_voxels(_load_mask(seg_img, idx), flip_axes)
                beginnings = _flip_voxels(_load_mask(endings_img, 2 * idx), flip_axes)
                endings = _flip_voxels(_load_mask(endings_img, 2 * idx + 1), flip_axes)
                streamlines = []
                if bundle_mask.any() and beginnings.any() and endings.any():
                    tom = np.asanyarray(
                        tom_img.dataobj[
                            ...,
                            TOM_VOLUMES_PER_BUNDLE * idx : TOM_VOLUMES_PER_BUNDLE * (idx + 1),
                        ],
                        dtype=np.float64,
                    )
                    streamlines = tractseg_prob_tracking.track(
                        _flip_voxels(tom, flip_axes),
                        max_nr_fibers=self.inputs.nr_fibers,
                        bundle_mask=bundle_mask,
                        start_mask=beginnings,
                        end_mask=endings,
                        nr_cpus=self.inputs.nr_cpus,
                        affine=flipped_affine,
                        spacing=float(zooms[0]),
                        verbose=False,
                        **TRACKING_SETTINGS,
                    )
                else:
                    LOGGER.warning(
                        'A mask of %s is empty, so its tractogram is empty.',
                        bundle,
                    )

                out_file = op.join(out_dir, f'{bundle}.tck')
                tractogram = nb.streamlines.Tractogram(streamlines, affine_to_rasmm=np.eye(4))
                nb.streamlines.save(tractogram, out_file)
                out_files.append(out_file)
                if len(streamlines):
                    found.append((out_file, bundle))

        self._results['out_files'] = out_files
        self._results['bundle_names'] = bundle_names
        self._results['found_files'] = [out_file for out_file, _ in found]
        self._results['found_bundle_names'] = [bundle for _, bundle in found]
        return runtime


def _load_mask(img, volume):
    return (np.asanyarray(img.dataobj[..., volume]) > 0).astype(np.uint8)
