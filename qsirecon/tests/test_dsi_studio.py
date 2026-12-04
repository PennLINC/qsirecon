"""Tests for the DSI Studio connectivity interface."""

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from qsirecon.interfaces.dsi_studio import (
    DSIStudioConnectivityMatrix,
    _sanitized_connectivity_matrix,
    _sanitized_network_measures,
)

# DSI Studio writes regions in ascending index order
REGIONS = ['A', 'B', 'C', 'D']
# Every region pair and every region has its own value, so any mix-up is visible.
# Real matrices are symmetric; this one is not, to tell row order from column order.
CONNECTIVITY = np.arange(1.0, 17.0).reshape(4, 4)
DEGREE = np.array([10.0, 20.0, 30.0, 40.0])


def _write_outputs(out_dir, names, keep=(0, 1, 2, 3)):
    """Write a matrix and network measures in the format of DSI Studio's own files."""
    keep = list(keep)
    names = [names[i] for i in keep]
    matfile = out_dir / 'o.atlas_dseg.count.pass.connectivity.mat'
    name_bytes = np.frombuffer(
        ''.join(f'{name}\n' for name in names).encode() + b'\x00',
        dtype=np.uint8,
    )
    savemat(matfile, {'connectivity': CONNECTIVITY[np.ix_(keep, keep)], 'name': name_bytes})

    network_file = out_dir / 'o.atlas_dseg.count.pass.network_measures.txt'
    degree = [str(DEGREE[i]) for i in keep]
    network_file.write_text(
        'density\t0.5\n'
        + '\t'.join(['network_measures', *names, '\n'])
        + '\t'.join(['degree(binary)', *degree, '\n']),
        encoding='utf-8',
    )
    return str(matfile), str(network_file)


def _load(files, labels):
    """Load the matrix and network measures for an atlas table."""
    labels = np.array(labels, dtype=object)
    matfile, network_file = files
    matrix = _sanitized_connectivity_matrix(matfile, labels)
    measures = _sanitized_network_measures(network_file, labels, 'atlas', 'count_pass')
    return matrix, measures


@pytest.mark.parametrize(
    'order',
    [
        pytest.param([0, 1, 2, 3], id='sorted'),
        pytest.param([3, 2, 1, 0], id='reversed'),
        pytest.param([2, 0, 3, 1], id='shuffled'),
    ],
)
@pytest.mark.parametrize(
    'names',
    [
        pytest.param(REGIONS, id='plain'),
        pytest.param(['Left A', 'Left B 1', 'Right A', 'Right B 1'], id='spaces'),
        pytest.param(['A (l)', 'A (r)', 'B^1', 'Cé'], id='special-characters'),
    ],
)
@pytest.mark.parametrize(
    'keep',
    [
        pytest.param([0, 1, 2, 3], id='complete'),
        pytest.param([0, 2, 3], id='missing-region'),
    ],
)
def test_regions_matched_by_name(tmp_path, order, names, keep):
    """Values follow their region into the atlas table's order; absent regions are zero."""
    files = _write_outputs(tmp_path, [name.replace(' ', '-') for name in names], keep)
    labels = [names[i] for i in order]
    present = np.isin(range(4), keep)

    matrix, measures = _load(files, labels)

    expected = np.where(np.outer(present, present), CONNECTIVITY, 0)
    np.testing.assert_array_equal(matrix, expected[np.ix_(order, order)])
    np.testing.assert_array_equal(
        measures['atlas_atlas_count_pass_degree_binary'],
        np.where(present, DEGREE, 0)[order],
    )
    assert list(measures['atlas_atlas_count_pass_region_ids']) == labels
    assert measures['atlas_atlas_count_pass_density'] == 0.5


@pytest.mark.parametrize(
    ('names', 'labels', 'match'),
    [
        # DSI Studio names regions without a label after the atlas file and the index
        pytest.param(
            ['A', 'B', 'C', 'atlas_dseg_7'],
            REGIONS,
            'not in the atlas labels file: atlas_dseg_7',
            id='unlabeled-same-length',
        ),
        pytest.param(
            ['A', 'B', 'C', 'atlas_dseg_4'],
            ['A', 'B', 'C'],
            'not in the atlas labels file: atlas_dseg_4',
            id='unlabeled-extra-region',
        ),
        pytest.param(['A', 'B', 'A', 'D'], ['A', 'B', 'A', 'D'], 'not unique.*: A$', id='dups'),
        pytest.param(
            ['A-1', 'A-1', 'C', 'D'],
            ['A 1', 'A-1', 'C', 'D'],
            'not unique.*: A-1$',
            id='dups-after-space-replacement',
        ),
    ],
)
def test_region_mismatch_raises(tmp_path, names, labels, match):
    """Regions that cannot be matched to one table row raise an error."""
    matfile, network_file = _write_outputs(tmp_path, names)
    labels = np.array(labels, dtype=object)

    with pytest.raises(ValueError, match=match):
        _sanitized_connectivity_matrix(matfile, labels)

    with pytest.raises(ValueError, match=match):
        _sanitized_network_measures(network_file, labels, 'atlas', 'count_pass')


def test_connectivity_matfile_unsorted_atlas(tmp_path, monkeypatch):
    """The merged matfile's values line up with its region IDs and labels."""
    monkeypatch.chdir(tmp_path)
    _write_outputs(tmp_path, ['Left-A', 'B', 'C', 'D'])
    labels_file = tmp_path / 'atlas_dseg.tsv'
    labels_file.write_text('index\tname\n4\tD\n3\tC\n0\tbackground\n2\tB\n1\tLeft A\n')
    fib_file = tmp_path / 'test.fib.gz'
    fib_file.touch()

    interface = DSIStudioConnectivityMatrix(
        input_fib=str(fib_file),
        atlas_name='atlas',
        atlas_labels_file=str(labels_file),
    )

    class _Runtime:
        cwd = str(tmp_path)

    interface._post_run_hook(_Runtime)

    merged = loadmat(tmp_path / 'atlas_connectivity.mat', simplify_cells=True)
    assert merged['atlas_atlas_region_ids'].tolist() == [4, 3, 2, 1]
    assert merged['atlas_atlas_region_labels'].tolist() == ['D', 'C', 'B', 'Left A']
    np.testing.assert_array_equal(
        merged['atlas_atlas_count_pass_connectivity'],
        CONNECTIVITY[::-1, ::-1],
    )
    np.testing.assert_array_equal(
        merged['atlas_atlas_count_pass_degree_binary'],
        DEGREE[::-1],
    )
