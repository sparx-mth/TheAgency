"""CPU conformance tests for membership, not benchmarks of navigation quality."""
import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from sparx_agency.core.planning.exploration.frontier_partitions import PARTITIONS, partition_cells
from sparx_agency.core.planning.exploration.frontier_partitions.vlfm import contour_to_frontiers
from sparx_agency.core.planning.exploration.frontier_ranking import accessible_frontiers
from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan, VALUES


def memberships(name, mask, resolution=0.1):
    groups = partition_cells(name, mask, mask, ~mask, resolution)
    return {frozenset(zip(rows.tolist(), cols.tolist())) for rows, cols in groups}


def test_vlfm_wrap_and_short_runs_match_released_splitter():
    # Indices along one cyclic contour. Gaps at 2, 5 and 8: the run at 9
    # continues across the seam at zero. The result is not a spatial CC.
    contour = np.column_stack((np.arange(12), np.zeros(12, int))).reshape(-1, 1, 2)
    valid = np.ones((1, 12), bool)
    valid[0, [2, 5, 8]] = False
    actual = contour_to_frontiers(contour, valid)
    assert [a[:, 0, 0].tolist() for a in actual] == [[9, 10, 11, 0, 1], [3, 4], [6, 7]]
    assert not contour_to_frontiers(contour[:2], np.ones_like(valid))
    assert not contour_to_frontiers(contour, np.zeros_like(valid))


def test_vlfm_simple_contour_order_and_unique_cell_ownership():
    grid = np.array([list(r) for r in ('...??..', '??#..?.', '.?#.#.?', '...#?..', '??#..#?')])
    free, unknown = grid == '.', grid == '?'
    mask = free & binary_dilation(unknown)
    groups = [sorted(zip(ys.tolist(), xs.tolist())) for ys, xs in partition_cells('vlfm_contour', mask, free, unknown, .1)]
    # Pinned SIMPLE -> interpolate_contour -> contour_to_frontiers, first claimant per cell.
    assert sorted(groups) == [[(0, 0), (0, 1), (0, 2), (1, 3)], [(0, 5), (1, 4), (1, 6)],
                              [(2, 0), (3, 0), (3, 1)], [(2, 5), (3, 5), (4, 4)], [(3, 6)]]


def test_cognav_area_counts_three_identical_channels_not_twelve_xy_pixels():
    mask = np.zeros((11, 19), bool)
    mask[np.arange(5), np.arange(2, 7)] = True    # five diagonal pixels form one 8-component
    mask[9, 12:16] = True                        # exactly 12 channel samples: not >12
    assert memberships('cognav_cc', mask) == {frozenset((i, i + 2) for i in range(5))}


def test_apexnav_recursive_metric_cut_and_parent_only_floor():
    mask = np.zeros((9, 40), bool)
    mask[3, 1:33] = True
    mask[7, 35:37] = True                        # only two: threshold is strictly >2
    runs = lambda n: {frozenset((3, x) for x in range(i, i + n)) for i in range(1, 33, n)}
    assert memberships('apexnav_pca', mask, 0.1) == runs(8)
    assert memberships('apexnav_pca', mask, 0.05) == runs(16)
    short = np.ones((1, 3), bool)
    # The centre lies on the cut. A surviving parent may have a one-cell child.
    assert memberships('apexnav_pca', short, 0.7) == {frozenset([(0, 0)]), frozenset([(0, 1), (0, 2)])}


def test_strive_dbscan_bridges_a_metric_gap_but_does_not_promote_noise():
    mask = np.zeros((7, 19), bool)
    mask[2, [1, 2, 3, 5, 6, 7, 14, 15, 16]] = True
    mask[6, 18] = True
    groups = memberships('strive_dbscan', mask)
    assert groups == {frozenset((2, x) for x in (1, 2, 3, 5, 6, 7)), frozenset((2, x) for x in (14, 15, 16))}
    assert memberships('strive_dbscan', mask, resolution=1.0) == set()


def test_strive_matches_released_open3d_kernel_when_reference_library_available():
    o3d = pytest.importorskip('open3d')  # oracle only, not a benchmark runtime dependency
    rng = np.random.default_rng(20261208)
    for resolution in (0.05, 0.1, 0.15, 0.3):
        for density in (0.03, 0.15, 0.5):
            mask = rng.random((15, 29)) < density
            cols, rows = np.nonzero(mask.T)
            xyz = np.column_stack((cols, rows, np.zeros_like(rows))) * resolution
            cloud = o3d.t.geometry.PointCloud(o3d.core.Tensor(xyz))
            labels = cloud.cluster_dbscan(eps=0.3, min_points=3).numpy()
            reference = {frozenset(zip(rows[labels == k], cols[labels == k])) for k in set(labels) if k >= 0}
            assert memberships('strive_dbscan', mask, resolution) == reference


@pytest.mark.parametrize('name', PARTITIONS)
def test_all_partitions_share_the_observed_reachable_boundary_and_goal_contract(name):
    plan = Plan().free(1., -2., 4., 2.).free(-5., -4., -3., -2.)  # disconnected island
    world = plan.world()
    original = world.grid.copy()
    cost = np.where(world.grid == VALUES.free, 1., np.inf)
    here = (2.05, .05)
    inv = accessible_frontiers(world, cost, None, here, 0., partition=name)
    counts = np.zeros_like(world.grid, dtype=int)
    assert inv.clusters and len(inv.goals) == len(inv.clusters)
    for goal, part in zip(inv.goals, inv.clusters):
        np.add.at(counts, (part.rows, part.cols), 1)
        assert part.size == part.rows.size == part.cols.size == goal.size_cells
        assert part.cell == goal.cell and np.isfinite(inv.distance_m[goal.cell[1], goal.cell[0]])
    assert counts.max() == 1 and np.array_equal(counts > 0, inv.cells)
    assert np.all(world.grid[inv.cells] == VALUES.free)
    assert not counts[plan.cells(-5., -4., -3., -2.)].any()
    assert np.array_equal(world.grid, original)
    blocked = np.full_like(cost, np.inf)
    assert accessible_frontiers(world, blocked, None, here, 0., partition=name).clusters == ()


@pytest.mark.parametrize('name', PARTITIONS)
def test_empty_mask_is_not_a_synthetic_frontier(name):
    assert not memberships(name, np.zeros((7, 15), bool))
