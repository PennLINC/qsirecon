# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""
Interfaces for TractSeg
~~~~~~~~~~~~~~~~~~~~~~~

TractSeg segments white matter bundles from fiber orientation peaks with
pretrained convolutional neural networks (Wasserthal et al., 2018).
"""

import importlib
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
    traits,
)

LOGGER = logging.getLogger('nipype.interface')

# The output types QSIRecon supports. TractSeg's tract orientation maps (TOM) and density map
# regression are not supported yet.
OUTPUT_TYPES = ('tract_segmentation', 'endings_segmentation')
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
    nr_cpus = traits.Int(1, usedefault=True, desc='number of CPU threads for PyTorch')


class _TractSegOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='4D image with one volume per bundle (or bundle end)')
    bundle_names = traits.List(traits.Str, desc='names of the volumes of out_file, in order')
    metadata = traits.Dict(desc='sidecar metadata for out_file')


class TractSeg(SimpleInterface):
    """Segment white matter bundles (or their ends) with TractSeg.

    This does what TractSeg's command-line tool does for peak inputs with the
    ``--single_output_file`` option and its default settings, but in Python,
    so that errors are raised rather than printed.
    """

    input_spec = _TractSegInputSpec
    output_spec = _TractSegOutputSpec

    def _run_interface(self, runtime):
        # TractSeg imports PyTorch, so import it only when it runs
        from tractseg.libs import direction_merger, img_utils
        from tractseg.python_api import run_tractseg

        output_type = self.inputs.output_type
        tract_definition = self.inputs.tract_definition
        if output_type == 'endings_segmentation' and tract_definition != 'TractQuerier+':
            raise ValueError('TractSeg only segments bundle ends with the TractQuerier+ bundles.')

        img = nb.load(self.inputs.peaks_file)
        check_peaks_image(img)
        data = np.asanyarray(img.dataobj, dtype=np.float32)

        # TractSeg's networks expect the voxel axes of MNI space. The peak directions are in world
        # coordinates, so flipping the voxel order is enough, as in TractSeg's own tool.
        data, flipped_axes = img_utils.flip_axis_to_match_MNI_space(data, img.affine)
        if flipped_axes:
            LOGGER.info('Flipping axes %s to match MNI space for TractSeg.', flipped_axes)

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

        bundle_names = get_tractseg_bundle_names(output_type, tract_definition)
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

        self._results['out_file'] = out_file
        self._results['bundle_names'] = bundle_names
        self._results['metadata'] = {
            'BundleNames': bundle_names,
            'TractSegOutputType': output_type,
            'TractDefinition': tract_definition,
            'Probabilities': self.inputs.get_probabilities,
            'Software': 'TractSeg',
            'SoftwareVersion': version('TractSeg'),
        }
        return runtime
