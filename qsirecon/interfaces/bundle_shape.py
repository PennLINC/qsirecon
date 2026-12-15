"""Calculate whole-bundle shape measures with trx-shape."""

import csv
import json
import os
import subprocess
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nb
import numpy as np
from nipype import logging
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)

from ..utils.misc import remove_non_alphanumeric

LOGGER = logging.getLogger('nipype.interface')

_REFERENCES = [
    'https://github.com/PennLINC/trx-shape',
    'https://doi.org/10.1016/j.neuroimage.2020.117329',
    'https://doi.org/10.52294/001c.154022',
    'https://scilpy.readthedocs.io/en/latest/scripts/scil_bundle_shape_measures.html',
]

# Pass the estimator settings explicitly so they match the sidecar and methods text.
TRX_SHAPE_SETTINGS = {
    'step': 0.5,
    'nodes': 100,
    'voxel': 1.0,
    'sigma': 1.0,
    'threshold': 0.1,
    'min-component': 10.0,
    'end-cell': 1.0,
}

_COLUMNS = {
    'bundle': 'Bundle name as assigned by the source tractography workflow.',
    'bundle_label': (
        'Alphanumeric bundle name that matches the BIDS bundle entity in per-bundle '
        'streamline filenames.'
    ),
    'n_streamlines': 'Number of streamlines in the input bundle.',
    'mean_length_mm': 'Mean polyline length of the original streamlines.',
    'median_length_mm': 'Median polyline length of the original streamlines.',
    'sd_length_mm': 'Standard deviation of the polyline lengths.',
    'min_length_mm': 'Minimum polyline length.',
    'max_length_mm': 'Maximum polyline length.',
    'span_mm': 'Mean distance between the two endpoints of each streamline (Scilpy convention).',
    'span_centers_mm': 'Distance between the two end-region centers.',
    'curl': 'Mean streamline length divided by span.',
    'volume_mm3': 'Enclosed volume of retained density isosurface components.',
    'voxel_volume_mm3': 'Volume of grid samples at or above the density isolevel.',
    'occupancy_volume_mm3': 'Volume of occupied grid voxels. Depends on streamline count.',
    'surface_area_mm2': 'Surface area of retained density isosurface components.',
    'diameter_mm': 'Diameter of a cylinder with the bundle volume and mean streamline length.',
    'elongation': 'Mean streamline length divided by the equivalent cylinder diameter.',
    'irregularity': 'Isosurface area divided by the lateral area of the equivalent cylinder.',
    **{
        f'quarter_{i}_volume_mm3': f'Grid volume assigned to centroid quarter {i} of 4.'
        for i in range(1, 5)
    },
    'trunk_volume_mm3': 'Grid volume assigned to the middle two centroid quarters.',
    'branch_volume_mm3': 'Grid volume assigned to the first and last centroid quarters.',
    'trunk_diameter_mm': 'Median equivalent raster diameter across centroid nodes in the trunk.',
    'total_end_area_mm2': 'Sum of the two projected end-region areas.',
    'total_end_radius_mm': 'Sum of the two end-region radii.',
}
_END_COLUMNS = {
    'area_mm2': 'Occupied raster area of endpoints projected onto the terminal plane.',
    'radius_mm': '1.5 times the mean endpoint distance from the end-region center.',
    'equiv_radius_mm': 'Radius of a circle with the projected end-region area.',
    'irregularity': 'Area of a circle with the end-region radius divided by the projected area.',
}
for _end in ('start', 'end'):
    _COLUMNS.update({f'{_end}_{key}': value for key, value in _END_COLUMNS.items()})


class _BundleShapeInputSpec(BaseInterfaceInputSpec):
    tck_files = InputMultiObject(File(exists=True), desc='per-bundle TCK tractograms')
    bundle_names = InputMultiObject(
        traits.Str(),
        desc='names corresponding to the TCK tractograms',
    )
    bundle_tractogram = File(exists=True, desc='segmented pyAFQ TRK or TRX with companion JSON')


class _BundleShapeOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='whole-bundle shape metrics TSV')
    metadata = traits.Dict(desc='column definitions, estimator settings, and citations')


class BundleShape(SimpleInterface):
    """Write one TSV row per reconstructed bundle and describe each column."""

    input_spec = _BundleShapeInputSpec
    output_spec = _BundleShapeOutputSpec
    _cmd = 'trx-shape'  # Checked by QSIRecon before running the workflow.

    def _run_interface(self, runtime):
        tck_files = self.inputs.tck_files if isdefined(self.inputs.tck_files) else []
        names = self.inputs.bundle_names if isdefined(self.inputs.bundle_names) else []
        if len(names) != len(tck_files) or len(set(names)) != len(names):
            raise ValueError('Bundle shape metrics require one unique name per TCK file.')

        env = {**os.environ, 'RAYON_NUM_THREADS': '1'}
        version_result = subprocess.run(
            [self._cmd, '--version'],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        version = version_result.stdout.strip().removeprefix(f'{self._cmd} ')

        out_file = Path(runtime.cwd) / 'bundle_shape.tsv'
        with TemporaryDirectory(dir=runtime.cwd) as tmp_dir:
            work_dir = Path(tmp_dir)
            if isdefined(self.inputs.bundle_tractogram):
                bundles = _pyafq_bundles(self.inputs.bundle_tractogram, work_dir)
            else:
                bundles = (
                    (name, path, _streamline_count(path))
                    for name, path in zip(names, tck_files, strict=True)
                )

            measured = failed = 0
            last_error = None
            table_file = work_dir / out_file.name
            with table_file.open('w', newline='') as fobj, closing(bundles):
                writer = csv.DictWriter(
                    fobj,
                    fieldnames=_COLUMNS,
                    delimiter='\t',
                    lineterminator='\n',
                    extrasaction='ignore',
                    restval='n/a',
                )
                writer.writeheader()
                for name, tck_file, n_streamlines in bundles:
                    measures = {}
                    if n_streamlines:
                        try:
                            measures = self._measure_bundle(name, tck_file, env)
                        except RuntimeError as exc:
                            LOGGER.warning('%s', exc)
                            last_error = exc
                            failed += 1
                        else:
                            measured += 1

                    row = {key: value for key, value in measures.items() if value is not None}
                    row.update(
                        bundle=name,
                        bundle_label=remove_non_alphanumeric(name),
                        n_streamlines=n_streamlines,
                    )
                    writer.writerow(row)

            if failed and not measured:
                raise RuntimeError(
                    f'trx-shape failed for all {failed} nonempty bundles. {last_error}'
                ) from last_error

            table_file.replace(out_file)

        self._results['out_file'] = str(out_file)
        self._results['metadata'] = _metadata(version)
        return runtime

    def _measure_bundle(self, name, tck_file, env):
        command = [self._cmd, 'shape', str(tck_file)]
        for key, value in TRX_SHAPE_SETTINGS.items():
            command.extend([f'--{key}', str(value)])
        result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
        if result.returncode:
            raise RuntimeError(
                f'trx-shape failed for bundle {name!r} (exit status {result.returncode}): '
                f'{result.stderr.strip()}'
            )

        try:
            metrics = json.loads(result.stdout)
            quarter_volumes = metrics['quarter_volumes_mm3']
            end_regions = metrics['end_regions']
            if not isinstance(quarter_volumes, list) or not isinstance(end_regions, list):
                raise TypeError('Expected lists for quarter_volumes_mm3 and end_regions.')

            for i, volume in enumerate(quarter_volumes, start=1):
                metrics[f'quarter_{i}_volume_mm3'] = volume

            for region in end_regions:
                end = region['end']
                for key in _END_COLUMNS:
                    metrics[f'{end}_{key}'] = region[key]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise RuntimeError(
                f'trx-shape returned invalid output for bundle {name!r}: {exc}'
            ) from exc

        return metrics


def _streamline_count(path):
    tck = nb.streamlines.load(path, lazy_load=True)
    count = tck.header.get('count')
    return int(count) if count is not None else sum(1 for _ in tck.streamlines)


def _pyafq_bundles(path, work_dir):
    from AFQ.utils.streamlines import SegmentedSFT, SegmentedTRX

    segmented = SegmentedSFT.fromfile(path)
    try:
        segmented.to_rasmm()
        tck_file = work_dir / 'bundle.tck'
        for name in sorted(segmented.bundle_names):
            streamlines = segmented.get_bundle(name).streamlines
            n_streamlines = len(streamlines)
            if n_streamlines:
                tractogram = nb.streamlines.Tractogram(streamlines, affine_to_rasmm=np.eye(4))
                nb.streamlines.save(tractogram, str(tck_file))

            yield name, tck_file, n_streamlines
    finally:
        if isinstance(segmented, SegmentedTRX):
            segmented.sft.close()


def _metadata(version):
    metadata = {
        'Description': (
            'Whole-bundle shape measures computed with trx-shape by Matt Cieslak based on the '
            'descriptors of Fang-Cheng Yeh, using Scilpy conventions for streamline span '
            'and end-region radius and irregularity. Quarters and endpoints follow the centroid '
            'computed from each bundle, oriented by its first streamline.'
        ),
        'SoftwareName': 'trx-shape',
        'SoftwareVersion': version,
        'ReferencesAndLinks': _REFERENCES,
        'Parameters': {
            'ResamplingStep': {'Value': TRX_SHAPE_SETTINGS['step'], 'Units': 'mm'},
            'CentroidNodes': TRX_SHAPE_SETTINGS['nodes'],
            'DensityGridSpacing': {'Value': TRX_SHAPE_SETTINGS['voxel'], 'Units': 'mm'},
            'GaussianSigma': {'Value': TRX_SHAPE_SETTINGS['sigma'], 'Units': 'mm'},
            'DensityThresholdFraction': TRX_SHAPE_SETTINGS['threshold'],
            'MinimumComponentVolume': {
                'Value': TRX_SHAPE_SETTINGS['min-component'],
                'Units': 'mm^3',
            },
            'EndpointRasterSpacing': {'Value': TRX_SHAPE_SETTINGS['end-cell'], 'Units': 'mm'},
            # The pinned trx-shape CLI fixes profile spacing at 1 mm.
            'ProfileRasterSpacing': {'Value': 1.0, 'Units': 'mm'},
        },
    }
    units = {'mm': 'mm', 'mm2': 'mm^2', 'mm3': 'mm^3'}
    for column, description in _COLUMNS.items():
        metadata[column] = {'Description': description}
        unit = units.get(column.rsplit('_', 1)[-1])
        if unit:
            metadata[column]['Units'] = unit
    return metadata
