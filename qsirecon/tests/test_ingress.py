"""QSIPrepDWIIngress resolves the dwiref under both QSIPrep naming schemes.

QSIPrep >= 27 names the b=0 reference after the series it accompanies
(``..._desc-preproc_dwiref.nii.gz``), so it cannot collide with the subject-level
dwiref template. Earlier versions wrote it without the ``desc``. QSIRecon has to
read both: the rename is not a reason to stop ingesting 26.x derivatives.
"""

import pytest

from qsirecon.interfaces.ingress import QSIPrepDWIIngress

PREFIX = 'sub-01_space-ACPC_desc-preproc'
NEW_NAME = f'{PREFIX}_dwiref.nii.gz'
OLD_NAME = 'sub-01_space-ACPC_dwiref.nii.gz'


def _derivatives(tmp_path, reference_names):
    """A minimal QSIPrep-style output tree; returns the preprocessed series."""
    dwi_dir = tmp_path / 'sub-01' / 'dwi'
    dwi_dir.mkdir(parents=True)

    series = dwi_dir / f'{PREFIX}_dwi.nii.gz'
    series.write_text('')
    for ext in ('.bval', '.bvec'):
        (dwi_dir / f'{PREFIX}_dwi{ext}').write_text('')
    for name in reference_names:
        (dwi_dir / name).write_text('')
    return series


@pytest.mark.parametrize(
    ('present', 'expected'),
    [
        pytest.param([NEW_NAME], NEW_NAME, id='new-only'),
        pytest.param([OLD_NAME], OLD_NAME, id='old-only'),
        # Precedence: a tree holding both must resolve to the new name. This is
        # what forces real conditional logic -- _get_if_exists mutates _results
        # and returns nothing, so it cannot be chained as an expression.
        pytest.param([NEW_NAME, OLD_NAME], NEW_NAME, id='both-new-wins'),
    ],
)
def test_dwiref_resolution(tmp_path, present, expected):
    series = _derivatives(tmp_path, present)
    result = QSIPrepDWIIngress(dwi_file=str(series)).run()
    assert result.outputs.dwi_ref.endswith(expected)


def test_dwiref_is_absent_when_no_reference_exists(tmp_path):
    """A missing reference is tolerated, not an error."""
    from nipype.interfaces.base import isdefined

    series = _derivatives(tmp_path, [])
    result = QSIPrepDWIIngress(dwi_file=str(series)).run()
    assert not isdefined(result.outputs.dwi_ref)


def test_noise_map_resolution(tmp_path):
    """Only the standard deviation map and sidecar for this DWI grid are ingressed."""
    from nipype.interfaces.base import isdefined

    series = _derivatives(tmp_path, [])
    prefix = 'sub-01_acq-A_run-1_space-ACPC_res-2mm'
    series = series.rename(series.with_name(f'{prefix}_desc-preproc_dwi.nii.gz'))
    for ext in ('bval', 'bvec'):
        (series.parent / f'{prefix}_desc-preproc_dwi.{ext}').touch()

    for prefix_other in ('sub-01_acq-A_run-1_space-ACPC_res-1mm', 'sub-01_acq-A_run-1'):
        (series.parent / f'{prefix_other}_stat-std_desc-noise_dwimap.nii.gz').touch()
    (series.parent / f'{prefix}_stat-rms_desc-noise_dwimap.nii.gz').touch()
    result = QSIPrepDWIIngress(dwi_file=str(series)).run()
    assert not isdefined(result.outputs.noise_map)

    stem = series.parent / f'{prefix}_stat-std_desc-noise_dwimap'
    noise_map = stem.with_suffix('.nii.gz')
    noise_json = stem.with_suffix('.json')
    noise_map.touch()
    noise_json.touch()
    result = QSIPrepDWIIngress(dwi_file=str(series)).run()
    assert result.outputs.noise_map == str(noise_map)
    assert result.outputs.noise_map_json == str(noise_json)
