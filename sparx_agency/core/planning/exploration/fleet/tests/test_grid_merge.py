import numpy as np
import pytest

from sparx_agency.core.planning.environment import OccupancyGrid2DParams
from sparx_agency.core.planning.exploration.fleet import FREE, OCCUPIED, UNKNOWN, GridPatch, SharedGrid, changed_patch

RES = 0.1


def shared(shape=(10, 10)):
    return SharedGrid(shape, OccupancyGrid2DParams(RES, 0.0, 0.0))


def patch(drone, origin, cells, stamp=0.0, resolution=RES):
    return GridPatch(drone, stamp, resolution, origin, np.asarray(cells, np.int8))


def test_each_drone_fills_what_the_other_has_not_seen():
    grid = shared()
    grid.apply(patch("R1", (0, 0), [[FREE, FREE]]))
    grid.apply(patch("R2", (5, 5), [[OCCUPIED]]))
    merged = grid.merged().grid
    assert merged[0, 0] == merged[0, 1] == FREE
    assert merged[5, 5] == OCCUPIED
    assert merged[9, 9] == UNKNOWN
    assert grid.sources() == ("R1", "R2")


def test_resending_a_patch_does_not_outvote_a_peer():
    grid = shared()
    for _ in range(5):
        grid.apply(patch("R1", (2, 2), [[FREE]]))
    grid.apply(patch("R2", (2, 2), [[OCCUPIED]]))
    assert grid.merged().grid[2, 2] == OCCUPIED


def test_a_drone_can_correct_its_own_earlier_view():
    grid = shared()
    grid.apply(patch("R1", (3, 3), [[OCCUPIED]]))
    grid.apply(patch("R1", (3, 3), [[FREE]]))
    assert grid.merged().grid[3, 3] == FREE


def test_majority_free_beats_a_single_occupied_vote():
    grid = shared()
    grid.apply(patch("R1", (1, 1), [[FREE]]))
    grid.apply(patch("R2", (1, 1), [[FREE]]))
    grid.apply(patch("R3", (1, 1), [[OCCUPIED]]))
    assert grid.merged().grid[1, 1] == FREE


def test_patch_outside_grid_or_wrong_resolution_is_refused():
    grid = shared()
    with pytest.raises(ValueError, match="leaves the grid"):
        grid.apply(patch("R1", (9, 9), [[FREE, FREE]]))
    with pytest.raises(ValueError, match="resolution"):
        grid.apply(patch("R1", (0, 0), [[FREE]], resolution=0.2))


def test_merged_grid_is_in_the_shared_world_frame():
    grid = SharedGrid((4, 4), OccupancyGrid2DParams(0.5, -1.0, 2.0))
    world = grid.merged()
    assert world.world_to_grid(-1.0, 2.0) == (0, 0)
    assert world.values.unknown == UNKNOWN


def test_changed_patch_sends_only_the_changed_box():
    before = np.full((6, 6), UNKNOWN, np.int8)
    after = before.copy()
    after[2, 1] = FREE
    after[3, 4] = OCCUPIED
    sent = changed_patch("R1", 1.0, RES, before, after)
    assert sent.origin_cell == (1, 2)
    assert sent.cells.shape == (2, 4)
    assert changed_patch("R1", 2.0, RES, after, after) is None


def test_changed_patch_round_trips_into_a_shared_grid():
    own = np.full((6, 6), UNKNOWN, np.int8)
    own[1:3, 1:4] = FREE
    grid = shared((6, 6))
    grid.apply(changed_patch("R1", 0.0, RES, None, own))
    np.testing.assert_array_equal(grid.merged().grid, own)


def test_bad_patch_values_are_refused():
    with pytest.raises(ValueError, match="FREE, OCCUPIED or UNKNOWN"):
        patch("R1", (0, 0), [[7]])
