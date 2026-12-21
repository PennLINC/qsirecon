"""Tests for the interfaces that map scalars to bundles."""

import nibabel as nb
import numpy as np
import pandas as pd
import pytest

from qsirecon.interfaces import scalar_mapping


def test_bundle_mapper_skips_multi_volume_images(tmp_path, monkeypatch):
    """Images with several volumes get no bundle statistics, and the 3D scalars still do.

    Averaging over the volumes of, for example, MAPMRI's ``param-mapcoeffs`` is meaningless.
    """
    warnings = []
    monkeypatch.setattr(
        scalar_mapping.LOGGER,
        'warning',
        lambda msg, *args: warnings.append(msg % args),
    )

    # MRtrix3's tckmap is not available to the unit tests.
    tdi_data = np.zeros((5, 5, 5), dtype=np.float32)
    tdi_data[1:4, 1:4, 1:4] = 2
    tdi_img = nb.Nifti1Image(tdi_data, np.eye(4))
    monkeypatch.setattr(scalar_mapping, '_get_tdi_img', lambda *args: tdi_img)

    # An image with a trailing singleton dimension is still a single scalar map.
    shapes = {'rtop': (5, 5, 5), 'mapcoeffs': (5, 5, 5, 22), 'msd': (5, 5, 5, 1)}
    recon_scalars = []
    for param, shape in shapes.items():
        path = tmp_path / f'sub-01_space-ACPC_model-mapmri_param-{param}_dwimap.nii.gz'
        nb.Nifti1Image(np.full(shape, 3, dtype=np.float32), np.eye(4)).to_filename(path)
        recon_scalars.append(
            {
                'path': str(path),
                'variable_name': param,
                'qsirecon_suffix': 'DIPYMAPMRI',
                'source_file': 'sub-01_space-ACPC_desc-preproc_dwi.nii.gz',
            }
        )

    dwiref = tmp_path / 'sub-01_space-ACPC_dwiref.nii.gz'
    tdi_img.to_filename(dwiref)
    tck_file = tmp_path / 'bundle.tck'
    tck_file.touch()
    work_dir = tmp_path / 'work'
    work_dir.mkdir()

    mapper = scalar_mapping.BundleMapper(
        recon_scalars=recon_scalars,
        dwiref_image=str(dwiref),
        tck_files=[str(tck_file), str(tck_file)],
        bundle_names=['AF_left', 'AF_right'],
        mapping_metadata={'qsirecon_suffix': 'DSIStudio', 'name': 'autotrack'},
    )
    outputs = mapper.run(cwd=str(work_dir)).outputs

    summary = pd.read_table(outputs.bundle_summary)
    assert summary['bundle'].tolist() == ['AF_left', 'AF_left', 'AF_right', 'AF_right']
    assert summary['variable_name'].tolist() == ['rtop', 'msd', 'rtop', 'msd']
    assert summary['mean'].tolist() == pytest.approx([3] * 4)
    assert summary['weighted_mean'].tolist() == pytest.approx([3] * 4)

    # One warning per image, not one per bundle
    assert len(warnings) == 1
    assert 'mapcoeffs' in warnings[0]
    assert '(5, 5, 5, 22)' in warnings[0]
