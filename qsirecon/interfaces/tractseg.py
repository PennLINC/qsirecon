# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""
Interfaces for TractSeg
~~~~~~~~~~~~~~~~~~~~~~~

TractSeg segments white matter bundles from fiber orientation peaks with
pretrained convolutional neural networks (Wasserthal et al., 2018).
"""

import importlib
import os
import os.path as op
import shutil
import tempfile
from importlib.metadata import version

import nibabel as nb
import numpy as np
from nipype import logging
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    OutputMultiObject,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)

LOGGER = logging.getLogger('nipype.interface')

# The output types QSIRecon supports. TractSeg's density map regression (dm_regression) is not
# supported yet.
OUTPUT_TYPES = ('tract_segmentation', 'endings_segmentation', 'TOM')
TRACT_DEFINITIONS = ('TractQuerier+', 'xtract')
TRACTSEG_TRACKING_ALGORITHMS = ('prob', 'det')
TOM_PARTS = ('Part1', 'Part2', 'Part3', 'Part4')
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


def get_tractseg_bundle_names(output_type, tract_definition):
    """Return the names of the volumes in TractSeg's output, in order.

    For ``endings_segmentation`` there are two volumes per bundle, ``<bundle>_b`` and
    ``<bundle>_e``, one for each end of the bundle.
    """
    from tractseg.data import dataset_specific_utils
    from tractseg.libs import exp_utils
    from tractseg.libs.system_config import get_config_name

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


def _split_4d_to_dir(img_file, names, out_dir, binary=False, vols_per_item=1, dtype=None):
    """Write volumes of a 4D NIfTI into ``<out_dir>/<name>.nii.gz`` files."""
    os.makedirs(out_dir, exist_ok=True)
    img = nb.load(img_file)
    data = np.asanyarray(img.dataobj)
    expected_vols = len(names) * vols_per_item
    if img.ndim != 4 or img.shape[3] != expected_vols:
        raise ValueError(
            f'Expected 4D image with {expected_vols} volumes in {img_file}, '
            f'got shape {img.shape}.'
        )
    for idx, name in enumerate(names):
        if vols_per_item == 1:
            vol = data[..., idx]
        else:
            vol = data[..., idx * vols_per_item : (idx + 1) * vols_per_item]
        if binary:
            vol = (vol >= 0.5).astype(np.uint8)
        elif dtype is not None:
            vol = np.asarray(vol, dtype=dtype)
        out_img = nb.Nifti1Image(np.ascontiguousarray(vol), img.affine)
        out_img.header.set_data_dtype(vol.dtype)
        out_img.to_filename(op.join(out_dir, f'{name}.nii.gz'))


def _has_streamlines(tck_path):
    """Return True if a .tck file contains at least one streamline."""
    tck = nb.streamlines.load(tck_path, lazy_load=True)
    count = tck.header.get('count')
    if count is not None:
        return int(count) > 0
    return any(True for _ in tck.streamlines)


class _TractSegInputSpec(BaseInterfaceInputSpec):
    peaks_file = File(
        exists=True,
        mandatory=True,
        desc='MRtrix CSD peaks (4D, 9 volumes), with directions in world coordinates',
    )
    output_type = traits.Enum(*OUTPUT_TYPES, usedefault=True, desc='what TractSeg segments')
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
        desc='4D tract segmentation mask image, required when output_type is TOM',
    )
    tom_dilation = traits.Int(
        1,
        usedefault=True,
        desc='dilation applied to tract segmentations when masking TOMs',
    )
    nr_cpus = traits.Int(1, usedefault=True, desc='number of CPU threads for PyTorch')


class _TractSegOutputSpec(TraitedSpec):
    out_file = File(
        exists=True,
        desc='4D image with one volume per bundle/ending, or 3 volumes per bundle for TOM',
    )
    bundle_names = traits.List(traits.Str, desc='names of the bundles/endings, in order')
    metadata = traits.Dict(desc='sidecar metadata for out_file')


class TractSeg(SimpleInterface):
    """Segment white matter bundles, their ends, or tract orientation maps with TractSeg.

    This does what TractSeg's command-line tool does for peak inputs with the
    ``--single_output_file`` option and its default settings, but in Python,
    so that errors are raised rather than printed.
    """

    input_spec = _TractSegInputSpec
    output_spec = _TractSegOutputSpec

    def _run_interface(self, runtime):
        # TractSeg imports PyTorch, so import it only when it runs
        from tractseg.libs import direction_merger, img_utils
        from tractseg.libs.system_config import SystemConfig
        from tractseg.python_api import run_tractseg

        # TractSeg 2.10 hardcodes SystemConfig.TRACT_SEG_HOME (~/.tractseg) instead of
        # SystemConfig.WEIGHTS_DIR ($TRACTSEG_WEIGHTS_DIR) when loading TOM weights.
        SystemConfig.TRACT_SEG_HOME = SystemConfig.WEIGHTS_DIR

        output_type = self.inputs.output_type
        tract_definition = self.inputs.tract_definition
        if output_type in ('endings_segmentation', 'TOM') and tract_definition != 'TractQuerier+':
            raise ValueError(
                f'TractSeg only supports "{output_type}" with the TractQuerier+ bundles.'
            )
        if output_type == 'TOM' and not isdefined(self.inputs.tract_segmentation_file):
            raise ValueError(
                'TractSeg requires "tract_segmentation_file" when output_type is "TOM".'
            )

        img = nb.load(self.inputs.peaks_file)
        check_peaks_image(img)
        data = np.asanyarray(img.dataobj, dtype=np.float32)

        # TractSeg's networks expect the voxel axes of MNI space. The peak directions are in world
        # coordinates, so flipping the voxel order is enough, as in TractSeg's own tool.
        data, flipped_axes = img_utils.flip_axis_to_match_MNI_space(data, img.affine)
        if flipped_axes:
            LOGGER.info('Flipping axes %s to match MNI space for TractSeg.', flipped_axes)

        bundle_names = get_tractseg_bundle_names(output_type, tract_definition)

        if output_type == 'TOM':
            # Run TOM part-by-part to avoid allocating a float64 (x, y, z, 216) array in
            # run_tractseg, and always use single_orientation=True as bin/TractSeg does.
            tom_kwargs = {
                **TRACTSEG_CLI_DEFAULTS,
                'single_orientation': True,
                'peak_threshold': 0.3,
                'TOM_dilation': self.inputs.tom_dilation,
            }
            seg = np.zeros((*data.shape[:3], 3 * len(bundle_names)), dtype=np.float32)
            with tempfile.TemporaryDirectory(dir=runtime.cwd) as tmp_dir:
                seg_dir = op.join(tmp_dir, 'bundle_segmentations')
                _split_4d_to_dir(
                    self.inputs.tract_segmentation_file,
                    bundle_names,
                    seg_dir,
                    binary=True,
                )
                offset = 0
                for part in TOM_PARTS:
                    part_seg = run_tractseg(
                        data,
                        output_type,
                        peak_regression_part=part,
                        tract_segmentations_path=seg_dir,
                        nr_cpus=self.inputs.nr_cpus,
                        tract_definition=tract_definition,
                        input_type='peaks',
                        **tom_kwargs,
                    )
                    for axis in flipped_axes:
                        part_seg = img_utils.flip_axis(part_seg, axis)
                    n_vols = part_seg.shape[3]
                    seg[..., offset : offset + n_vols] = part_seg.astype(np.float32, copy=False)
                    offset += n_vols
            if offset != 3 * len(bundle_names):
                raise RuntimeError(
                    f'TractSeg TOM returned {offset} volumes for {len(bundle_names)} bundles '
                    f'(expected {3 * len(bundle_names)}).'
                )
            dtype = np.float32
        else:
            # Halve TractSeg's peak memory use without changing its results
            original_predict = direction_merger.get_seg_single_img_3_directions
            direction_merger.get_seg_single_img_3_directions = _predict_mean_of_3_directions
            try:
                seg = run_tractseg(
                    data,
                    output_type,
                    get_probs=self.inputs.get_probabilities,
                    nr_cpus=self.inputs.nr_cpus,
                    tract_definition=tract_definition,
                    input_type='peaks',
                    **TRACTSEG_CLI_DEFAULTS,
                )
            finally:
                direction_merger.get_seg_single_img_3_directions = original_predict

            for axis in flipped_axes:
                seg = img_utils.flip_axis(seg, axis)

            if seg.shape[3] != len(bundle_names):
                raise RuntimeError(
                    f'TractSeg returned {seg.shape[3]} volumes for {len(bundle_names)} bundles.'
                )
            dtype = np.float32 if self.inputs.get_probabilities else np.uint8

        out_img = nb.Nifti1Image(np.ascontiguousarray(seg, dtype=dtype), img.affine, img.header)
        out_img.header.set_data_dtype(dtype)
        out_img.header.set_intent('none')
        out_file = op.join(runtime.cwd, f'{output_type}.nii.gz')
        out_img.to_filename(out_file)

        metadata = {
            'BundleNames': bundle_names,
            'TractSegOutputType': output_type,
            'TractDefinition': tract_definition,
            'Software': 'TractSeg',
            'SoftwareVersion': version('TractSeg'),
        }
        if output_type != 'TOM':
            metadata['Probabilities'] = self.inputs.get_probabilities

        self._results['out_file'] = out_file
        self._results['bundle_names'] = bundle_names
        self._results['metadata'] = metadata
        return runtime


class _TractSegTrackingInputSpec(BaseInterfaceInputSpec):
    peaks_file = File(
        exists=True,
        mandatory=True,
        desc='MRtrix CSD peaks (4D, 9 volumes), used as the reference image',
    )
    tract_segmentation_file = File(
        exists=True,
        mandatory=True,
        desc='4D tract segmentation mask image',
    )
    endings_segmentation_file = File(
        exists=True,
        mandatory=True,
        desc='4D endings segmentation mask image',
    )
    tom_file = File(
        exists=True,
        mandatory=True,
        desc='4D Tract Orientation Maps (TOM) image (3 volumes per bundle)',
    )
    bundle_names = traits.List(
        traits.Str,
        mandatory=True,
        desc='ordered bundle names matching tract_segmentation_file and tom_file',
    )
    endings_names = traits.List(
        traits.Str,
        mandatory=True,
        desc='ordered endings names matching endings_segmentation_file',
    )
    algorithm = traits.Enum(
        *TRACTSEG_TRACKING_ALGORITHMS,
        usedefault=True,
        desc="tracking algorithm: 'prob' (TractSeg probabilistic) or 'det' (MRtrix FACT)",
    )
    nr_fibers = traits.Int(
        2000,
        usedefault=True,
        desc='number of streamlines to generate per bundle',
    )
    tracking_dilation = traits.Int(
        0,
        usedefault=True,
        desc='dilation applied to bundle and endpoint masks during tracking',
    )
    filter_by_endpoints = traits.Bool(
        True,
        usedefault=True,
        desc='filter streamlines by bundle mask and endpoint masks',
    )
    bundles = traits.List(
        traits.Str,
        desc='subset of bundle names to track (default: all bundles)',
    )
    nr_cpus = traits.Int(1, usedefault=True, desc='number of CPUs to use for tracking')


class _TractSegTrackingOutputSpec(TraitedSpec):
    tck_files = OutputMultiObject(
        File(exists=True),
        desc='per-bundle streamline files (.tck) for bundles with at least one streamline',
    )
    bundle_names = OutputMultiObject(
        traits.Str,
        desc='bundle names corresponding to tck_files',
    )


class TractSegTracking(SimpleInterface):
    """Run bundle-specific tractography from TractSeg segmentations, endings, and TOMs."""

    input_spec = _TractSegTrackingInputSpec
    output_spec = _TractSegTrackingOutputSpec

    def _run_interface(self, runtime):
        import multiprocessing
        from types import SimpleNamespace

        from tractseg.libs import fiber_utils, tracking, tractseg_prob_tracking

        all_bundles = list(self.inputs.bundle_names)
        if isdefined(self.inputs.bundles) and self.inputs.bundles:
            unknown = sorted(set(self.inputs.bundles) - set(all_bundles))
            if unknown:
                raise ValueError(
                    f'Unknown TractSeg bundle names: {", ".join(unknown)}.'
                )
            target_bundles = list(dict.fromkeys(self.inputs.bundles))
        else:
            target_bundles = all_bundles

        if self.inputs.algorithm == 'prob':
            tracking_software = 'tractseg'
            tracking_algorithm = 'fixed_prob'
        else:
            tracking_software = 'mrtrix'
            tracking_algorithm = 'FACT'

        found_tck_files = []
        found_bundle_names = []

        # tractseg_prob_tracking and fiber_utils share module globals (_PEAKS, _FIBER_BATCHES,
        # etc.) across multiprocessing.Pool workers, which requires the 'fork' start method.
        # Under Nipype's MultiProc (forkserver/spawn), default Pool workers see None.
        orig_prob_mp = tractseg_prob_tracking.multiprocessing
        orig_fiber_mp = fiber_utils.multiprocessing
        if 'fork' in multiprocessing.get_all_start_methods():
            fork_mp = SimpleNamespace(Pool=multiprocessing.get_context('fork').Pool)
            tractseg_prob_tracking.multiprocessing = fork_mp
            fiber_utils.multiprocessing = fork_mp

        try:
            with tempfile.TemporaryDirectory(dir=runtime.cwd) as tmp_dir:
                _split_4d_to_dir(
                    self.inputs.tract_segmentation_file,
                    all_bundles,
                    op.join(tmp_dir, 'bundle_segmentations'),
                    binary=True,
                )
                _split_4d_to_dir(
                    self.inputs.endings_segmentation_file,
                    list(self.inputs.endings_names),
                    op.join(tmp_dir, 'endings_segmentations'),
                    binary=True,
                )
                _split_4d_to_dir(
                    self.inputs.tom_file,
                    all_bundles,
                    op.join(tmp_dir, 'TOM'),
                    binary=False,
                    vols_per_item=3,
                    dtype=np.float32,
                )

                tracking_folder = 'trackings'
                for bundle in target_bundles:
                    tracking.track(
                        bundle,
                        self.inputs.peaks_file,
                        tmp_dir,
                        tracking_on_FODs=False,
                        tracking_software=tracking_software,
                        tracking_algorithm=tracking_algorithm,
                        filter_by_endpoints=self.inputs.filter_by_endpoints,
                        output_format='tck',
                        nr_fibers=self.inputs.nr_fibers,
                        nr_cpus=self.inputs.nr_cpus,
                        tracking_folder=tracking_folder,
                        dilation=self.inputs.tracking_dilation,
                    )
                    src_tck = op.join(tmp_dir, tracking_folder, f'{bundle}.tck')
                    if not op.exists(src_tck) or not _has_streamlines(src_tck):
                        LOGGER.warning(
                            'TractSeg tracking produced no streamlines for bundle %s; skipping.',
                            bundle,
                        )
                        continue

                    dst_tck = op.join(runtime.cwd, f'{bundle}.tck')
                    shutil.move(src_tck, dst_tck)
                    found_tck_files.append(dst_tck)
                    found_bundle_names.append(bundle)
        finally:
            tractseg_prob_tracking.multiprocessing = orig_prob_mp
            fiber_utils.multiprocessing = orig_fiber_mp

        self._results['tck_files'] = found_tck_files
        self._results['bundle_names'] = found_bundle_names
        return runtime
