"""The locally designed partitions on floor plans small enough to check by eye.

Each test draws one situation the rules were written for -- a sliver, a
wall, a long boundary, a pocket -- and reads the membership, as the ports
are tested in ``test_frontier_partitions.py``: sets of members per group,
never counts alone. Maps are 0.1 m unless a test is about the resolution.
"""
import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from sparx_agency.core.planning.exploration.frontier_partitions import LOCAL, PARTITIONS, PUBLISHED, partition_cells
from sparx_agency.core.planning.exploration.frontier_partitions.across import facing_pairs
from sparx_agency.core.planning.exploration.frontier_partitions.facing import face_normals
from sparx_agency.core.planning.exploration.frontier_partitions.fragments import settle_fragments
from sparx_agency.core.planning.exploration.frontier_partitions.frame_cut import frame_cut, principal_axis
from sparx_agency.core.planning.exploration.frontier_partitions.links import clear_between, linked_groups
from sparx_agency.core.planning.exploration.frontier_partitions.openings import RULES
from sparx_agency.core.planning.exploration.frontier_partitions.scales import FLOOR_M, JOIN_M, VIEW_M, VISIT_M, cells

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
FREE, WALL, UNKNOWN = 0, 1, 2
ALONG = ('opening_visit', 'opening_view')      # joined along the boundary only
ACROSS = 'body_visit'                          # ... and across unknown


class Plan:
    """A floor plan on an all-unknown grid; rectangles are ``[row0, row1) x [col0, col1)`` in cells."""

    def __init__(self, rows, cols):
        self.grid = np.full((rows, cols), UNKNOWN, dtype=np.int8)

    def floor(self, r0, r1, c0, c1):
        self.grid[r0:r1, c0:c1] = FREE
        return self

    def wall(self, r0, r1, c0, c1):
        self.grid[r0:r1, c0:c1] = WALL
        return self

    def unknown(self, r0, r1, c0, c1):
        self.grid[r0:r1, c0:c1] = UNKNOWN
        return self

    def masks(self):
        free, unknown = self.grid == FREE, self.grid == UNKNOWN
        return free & binary_dilation(unknown, structure=CROSS), free, unknown

    def groups(self, name, resolution=0.1):
        return [frozenset(zip(rows.tolist(), cols.tolist()))
                for rows, cols in partition_cells(name, *self.masks(), resolution)]


def test_the_three_rules_are_one_reference_and_two_that_each_change_one_thing():
    assert LOCAL == ('opening_visit', 'opening_view', 'body_visit') and set(RULES) == set(LOCAL)
    assert PARTITIONS == ('baseline',) + PUBLISHED + LOCAL and len(set(PARTITIONS)) == len(PARTITIONS)
    reference = RULES['opening_visit']
    assert reference == (VISIT_M, False)
    assert RULES['opening_view'] == (VIEW_M, False) and VIEW_M < VISIT_M      # the frame alone
    assert RULES['body_visit'] == (VISIT_M, True)                             # the join across unknown alone


# -- one opening: what a body cannot pass between -----------------------------------------------------------------
def sliver(width=3):
    """Two rooms of floor either side of a strip of unknown ``width`` cells wide: a shadow, a boundary down each flank."""
    plan = Plan(20, 27 + width).wall(0, 20, 0, 27 + width)
    return plan.floor(2, 18, 2, 12).floor(2, 18, 12 + width, 25 + width).unknown(2, 18, 12, 12 + width)


@pytest.mark.parametrize('name', LOCAL)
def test_the_two_flanks_of_a_sliver_are_one_opening_where_touching_cells_make_two(name):
    plan = sliver()
    west, east = {(r, 11) for r in range(2, 18)}, {(r, 15) for r in range(2, 18)}
    assert set(plan.groups('cognav_cc')) == {frozenset(west), frozenset(east)}   # two boundaries on the map
    assert plan.groups(name) == [frozenset(west | east)]                         # one place in a picture


@pytest.mark.parametrize('name', LOCAL)
def test_a_wall_between_two_boundaries_is_never_crossed(name):
    # Two rooms side by side, unknown above both, and between them a wall three cells thick.
    plan = sliver().wall(2, 18, 12, 15).unknown(1, 2, 2, 28)
    west, east = {(2, c) for c in range(2, 12)}, {(2, c) for c in range(15, 28)}
    assert cells(JOIN_M, 0.1) >= 4                           # their ends are four cells apart: near enough to join
    assert set(plan.groups(name)) == {frozenset(west), frozenset(east)}
    # The same cells with the wall gone from between their ends are one opening.
    assert plan.unknown(2, 3, 12, 15).groups(name) == [frozenset(west | east)]


def test_the_flanks_of_a_shadow_a_body_passes_are_two_openings_and_one_body():
    # The sliver again, a metre and a half wide: a body passes between its flanks, and both look into one space.
    plan = sliver(width=15)
    west, east = {(r, 11) for r in range(2, 18)}, {(r, 27) for r in range(2, 18)}
    assert cells(JOIN_M, 0.1) < 15
    for name in ALONG:
        assert set(plan.groups(name)) == {frozenset(west), frozenset(east)}
    assert plan.groups(ACROSS) == [frozenset(west | east)]


@pytest.mark.parametrize('name', LOCAL)
def test_the_floor_seen_through_a_doorway_is_one_opening(name):
    # A room, a doorway in its east wall, and beyond it a sliver of floor two cells wide: a boundary down each edge.
    plan = Plan(24, 40).wall(2, 22, 2, 20).floor(3, 21, 3, 19).floor(11, 13, 19, 34)
    groups = plan.groups(name)
    assert len(groups) == 1 and {(11, 25), (12, 25), (11, 33), (12, 33)} <= groups[0]
    longer = Plan(24, 90).wall(2, 22, 2, 20).floor(3, 21, 3, 19).floor(11, 13, 19, 85)
    parts = longer.groups(name)
    assert len(parts) == 2 + (name == 'opening_view')        # 6.6 m of it: two visits, or three views
    for part in parts:                                       # cut across, never along: both edges in every part
        assert {r for r, _ in part} == {11, 12}


# -- one frame: what is wider is more than one question -----------------------------------------------------------
def boundary(length):
    """Floor with ``length`` cells of straight boundary along its top edge, walls elsewhere."""
    return Plan(12, length + 4).wall(1, 12, 0, length + 4).floor(1, 10, 2, length + 2)


@pytest.mark.parametrize('name, frame_m', [(name, RULES[name][0]) for name in LOCAL])
def test_a_long_boundary_is_cut_into_the_fewest_even_parts(name, frame_m):
    widest = cells(frame_m, 0.1) + 1                         # that many cells are a frame from end cell to end cell
    assert [len(g) for g in boundary(widest).groups(name)] == [widest]
    assert [len(g) for g in boundary(widest + 1).groups(name)] == [(widest + 1) // 2] * 2
    parts = {3.0: 4, 5.0: 2}[frame_m]
    assert [len(g) for g in boundary(100).groups(name)] == [100 // parts] * parts
    # Halving at the mean until each part is within 0.65 m of its own cuts the same ten metres into eight.
    assert sorted(len(g) for g in boundary(100).groups('apexnav_pca')) == [12] * 4 + [13] * 4


@pytest.mark.parametrize('name, frame_m', [(name, RULES[name][0]) for name in LOCAL])
def test_the_rule_is_stated_in_metres_not_cells(name, frame_m):
    parts = {3.0: 4, 5.0: 2}[frame_m]
    assert [len(g) for g in boundary(100).groups(name, resolution=0.1)] == [100 // parts] * parts    # ten metres
    assert [len(g) for g in boundary(200).groups(name, resolution=0.05)] == [200 // parts] * parts   # ten metres
    assert boundary(40).groups(name, resolution=0.05) == [frozenset((1, c) for c in range(2, 42))]   # two metres


def radii(plan, name):
    """How far, in metres, the farthest cell of each group lies from the group's own centre."""
    out = []
    for group in plan.groups(name):
        cells_of = np.array(sorted(group), dtype=float)
        out.append(0.1 * float(np.hypot(*(cells_of - cells_of.mean(axis=0)).T).max()))
    return out


@pytest.mark.parametrize('name, frame_m', [(name, RULES[name][0]) for name in LOCAL])
def test_no_cluster_is_wider_than_its_frame_but_for_a_fragment_folded_into_it(name, frame_m):
    rng = np.random.default_rng(591208)
    widest = 0.0
    for _ in range(25):
        # Blobs of floor in unknown: long, ragged boundaries of every shape.
        grid = np.full((90, 120), UNKNOWN, dtype=np.int8)
        for _ in range(12):
            r, c = rng.integers(5, 70), rng.integers(5, 95)
            grid[r:r + rng.integers(4, 22), c:c + rng.integers(4, 30)] = FREE
        for _ in range(6):
            r, c = rng.integers(5, 80), rng.integers(5, 110)
            grid[r:r + rng.integers(1, 3), c:c + rng.integers(2, 12)] = WALL
        plan = Plan(1, 1)
        plan.grid = grid
        widest = max([widest] + radii(plan, name))
    # Every part is cut to within half a frame of its centre; a fragment under the floor that hangs on it by a
    # link is folded in afterwards and may reach that much further.
    assert 0.4 * frame_m < widest <= 0.5 * frame_m + JOIN_M + FLOOR_M


def facing_blocks(seed, rows=70, cols=90):
    """Two blocks of floor with ragged edges, two to four and a half metres of unknown between them and unknown all round."""
    rng = np.random.RandomState(seed)
    plan = Plan(rows, cols)
    gap, left = rng.randint(20, 46), 22
    for row in range(4, rows - 4):
        plan.floor(row, row + 1, 4, left + rng.randint(-2, 3))
        plan.floor(row, row + 1, left + gap + rng.randint(-2, 3), cols - 4)
    for _ in range(rng.randint(2, 6)):                       # stubs of wall along either inner edge
        row = rng.randint(5, rows - 8)
        side = left if rng.rand() < 0.5 else left + gap
        plan.wall(row, row + rng.randint(1, 4), side - 3, side + 3)
    return plan


def test_a_fragment_is_folded_along_the_boundary_never_across_the_unknown():
    # On this map a cut leaves a few cells of one block's edge on their own. They look across the unknown at the
    # other block, and folded along THAT link they joined a part on the far side of it: a cluster 4.45 m from
    # its centre to its farthest cell, in a rule that cuts to 2.5. Folded along the boundary it is 2.1.
    bound = 0.5 * VISIT_M + JOIN_M + FLOOR_M
    assert max(radii(facing_blocks(363), ACROSS)) == pytest.approx(2.10, abs=0.01) and bound < 4.45
    for seed in range(360, 380):
        assert max(radii(facing_blocks(seed), ACROSS)) <= bound, seed


# -- too small to ask about ---------------------------------------------------------------------------------------
@pytest.mark.parametrize('name', LOCAL)
def test_a_speck_is_noise_and_a_gap_a_body_passes_is_not(name):
    room = lambda: Plan(16, 16).wall(0, 16, 0, 16).floor(2, 14, 2, 14)
    assert cells(FLOOR_M, 0.1) == 5
    assert room().unknown(7, 8, 7, 8).groups(name) == []                    # one unseen cell: four round it
    assert [len(g) for g in room().unknown(7, 8, 7, 9).groups(name)] == [6]  # two: six round it


def test_a_fragment_joins_the_part_it_hangs_on_and_a_lone_one_is_dropped():
    labels = np.array([0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3])
    pairs = np.array([[4, 5], [5, 6], [6, 7], [6, 8], [13, 14]])
    settled = settle_fragments(labels, pairs, floor=5)
    assert settled.tolist() == [0] * 5 + [2, 2] + [2] * 6 + [-1, -1]         # two links to part 2, one to part 0
    assert settle_fragments(np.array([0, 0, 1]), np.array([[1, 2]]), floor=5).tolist() == [-1, -1, -1]
    assert settle_fragments(np.zeros(0, dtype=int), np.zeros((0, 2), dtype=int), floor=5).size == 0


# -- one body: what lies behind -----------------------------------------------------------------------------------
def pocket(depth=9):
    """Two rooms with a pocket of unknown ``depth`` cells deep between them: each sees one side of it, a wall round the rest."""
    plan = Plan(25 + depth, 30).wall(0, 25 + depth, 0, 30)
    plan.floor(4, 11, 4, 24)                                 # the north room
    plan.floor(11 + depth, 19 + depth, 4, 24)                # the south room
    return plan.unknown(11, 11 + depth, 12, 20)              # the pocket, from one room to the other


def test_a_pocket_is_one_body_from_either_side_of_a_wall():
    plan = pocket()
    north, south = {(10, c) for c in range(12, 20)}, {(20, c) for c in range(12, 20)}
    for name in ALONG:
        assert set(plan.groups(name)) == {frozenset(north), frozenset(south)}    # two ways in, a metre apart
    assert plan.groups(ACROSS) == [frozenset(north | south)]                     # one place behind both
    # Deeper than a visit reaches, the two sides do not look at each other: two places again.
    assert cells(VISIT_M, 0.1) < 55 and len(pocket(depth=55).groups(ACROSS)) == 2


@pytest.mark.parametrize('name', LOCAL)
def test_two_boundaries_side_by_side_that_look_the_same_way_stay_two(name):
    # Two rooms, a wall between them and nothing known above either. For all the map says one unseen space lies
    # behind both; but neither boundary looks at the other, and a visit to one maps nothing of the other's.
    plan = Plan(20, 30).wall(0, 20, 0, 30).floor(6, 18, 2, 14).floor(6, 18, 15, 28).unknown(0, 6, 0, 30)
    west, east = {(6, c) for c in range(2, 14)}, {(6, c) for c in range(15, 28)}
    assert set(plan.groups(name)) == {frozenset(west), frozenset(east)}


@pytest.mark.parametrize('name', LOCAL)
def test_boundaries_that_meet_round_the_corner_of_a_block_are_one_opening(name):
    # Floor along the west and the south of a block of unknown: one boundary, bent round the block's corner.
    plan = Plan(30, 30).wall(0, 30, 0, 30).floor(6, 24, 4, 12).floor(16, 24, 4, 22).unknown(6, 16, 12, 20)
    west, south = {(r, 11) for r in range(6, 16)}, {(16, c) for c in range(12, 20)}
    assert plan.groups(name) == [frozenset(west | south)]


def test_leaks_through_a_wall_are_not_gathered_into_a_body():
    # A room whose north wall has four gaps two cells wide; a metre of unknown; a second room looking back at it.
    plan = Plan(30, 40).wall(0, 30, 0, 40).floor(18, 26, 2, 38).unknown(7, 17, 2, 38).floor(2, 7, 2, 38)
    for col in (6, 14, 22, 30):
        plan.floor(17, 18, col, col + 2)
    frontier, _, unknown = plan.masks()
    rows, cols = np.nonzero(frontier)
    assert int((rows == 17).sum()) == 8 and int((rows == 6).sum()) == 36
    # The leaks do look at the far room's boundary across the unknown ...
    pairs = facing_pairs(unknown, rows, cols, face_normals(unknown, rows, cols, 3), cells(VISIT_M, 0.1))
    assert ((rows[pairs[:, 0]] == 6) & (rows[pairs[:, 1]] == 17)).any()
    # ... and still belong to nothing: a stretch a body cannot pass is left out before the far side is read, so
    # a wall's leaks neither add up to a body through the unknown behind it nor hang on the boundary opposite.
    assert plan.groups(ACROSS) == [frozenset((6, c) for c in range(2, 38))]


# -- the contract every partition keeps ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', LOCAL)
def test_groups_are_disjoint_ordered_and_the_same_every_time(name):
    rng = np.random.default_rng(20261208)
    for _ in range(40):
        grid = rng.choice([FREE, WALL, UNKNOWN], size=(24, 37), p=[0.6, 0.1, 0.3]).astype(np.int8)
        plan = Plan(1, 1)
        plan.grid = grid
        frontier, free, unknown = plan.masks()
        first = [(rows.copy(), cols.copy()) for rows, cols in partition_cells(name, frontier, free, unknown, 0.1)]
        again = [(rows.copy(), cols.copy()) for rows, cols in partition_cells(name, frontier, free, unknown, 0.1)]
        assert len(first) == len(again) and all(np.array_equal(a, c) and np.array_equal(b, d)
                                                for (a, b), (c, d) in zip(first, again))
        taken = np.zeros(grid.shape, dtype=int)
        starts = []
        for rows, cols in first:
            np.add.at(taken, (rows, cols), 1)
            flat = rows * grid.shape[1] + cols
            assert (np.diff(flat) > 0).all() and rows.size >= cells(FLOOR_M, 0.1)   # raster order, over the floor
            starts.append(int(flat[0]))
        assert taken.max(initial=0) <= 1 and not taken[~frontier].any()
        assert starts == sorted(starts)


@pytest.mark.parametrize('name', LOCAL)
def test_membership_does_not_depend_on_where_the_map_puts_the_room(name):
    plan = pocket()
    moved = Plan(60, 70)
    moved.grid[19:53, 33:63] = plan.grid
    shifted = {frozenset((r + 19, c + 33) for r, c in group) for group in plan.groups(name)}
    assert shifted and set(moved.groups(name)) == shifted


# -- the parts the rules are made of ------------------------------------------------------------------------------
def test_a_link_does_not_slip_between_two_wall_cells_that_touch_at_a_corner():
    where = np.array([[0, 0], [1, 1], [2, 0]])
    blocked = np.zeros((2, 3), dtype=bool)
    blocked[0, 1] = blocked[1, 0] = True                     # (x=1, y=0) and (x=0, y=1): a wall on the diagonal
    assert clear_between(blocked, where, np.array([[0, 1]])).tolist() == [False]
    blocked[1, 0] = False
    assert clear_between(blocked, where, np.array([[0, 1], [0, 2]])).tolist() == [True, False]
    assert clear_between(blocked, where, np.zeros((0, 2), dtype=int)).size == 0
    assert linked_groups(np.zeros((0, 2), dtype=int), 3).tolist() == [0, 1, 2]


def test_a_cell_faces_its_own_unknown_not_the_unknown_behind_a_wall_beside_it():
    # Floor with unknown above it; at its east end a wall, and unknown behind the wall.
    plan = Plan(8, 14).wall(0, 8, 0, 1).floor(3, 7, 1, 9).wall(0, 8, 9, 10).wall(7, 8, 0, 10)
    frontier, _, unknown = plan.masks()
    rows, cols = np.nonzero(frontier)
    assert rows.tolist() == [3] * 8 and unknown[:, 10:].all()
    normals = face_normals(unknown, rows, cols, 3)
    assert np.allclose(normals, (0.0, -1.0))                 # every cell of the edge looks straight up, the last too
    # The two flanks of a sliver face each other and do not cancel.
    frontier, _, unknown = sliver().masks()
    rows, cols = np.nonzero(frontier)
    normals = face_normals(unknown, rows, cols, 3)
    assert np.allclose(normals[cols == 11], (1.0, 0.0)) and np.allclose(normals[cols == 15], (-1.0, 0.0))


def test_a_cell_is_paired_with_what_its_look_across_the_unknown_ends_on():
    def looks(plan, reach=30):
        frontier, _, unknown = plan.masks()
        rows, cols = np.nonzero(frontier)
        pairs = facing_pairs(unknown, rows, cols, face_normals(unknown, rows, cols, 3), reach)
        return {(tuple(map(int, (rows[a], cols[a]))), tuple(map(int, (rows[b], cols[b])))) for a, b in pairs}

    # Two strips of floor ten cells apart: every cell of one ends on the other; each pair is listed once.
    facing_rows = Plan(16, 12).wall(0, 16, 0, 12).floor(2, 3, 2, 10).floor(13, 14, 2, 10).unknown(3, 13, 2, 10)
    pairs = looks(facing_rows)
    assert all(a[0] == 2 and b[0] == 13 for a, b in pairs) and {((2, c), (13, c)) for c in range(2, 10)} <= pairs
    assert looks(facing_rows, reach=9) == set()                   # ten cells of unknown: out of a nine-cell reach
    # A wall the look ends on is seen: nothing is paired with it, nor through it.
    assert looks(Plan(16, 12).wall(0, 16, 0, 12).floor(2, 3, 2, 10).floor(13, 14, 2, 10).unknown(3, 8, 2, 10)) == set()
    # One straight boundary looks past itself.
    assert looks(boundary(40)) == set()
    assert facing_pairs(np.zeros((4, 4), dtype=bool), np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)), 5).shape == (0, 2)


def test_the_cut_is_even_and_does_not_depend_on_the_order_the_cells_come_in():
    rng = np.random.default_rng(7)
    line = np.column_stack((np.arange(100), np.zeros(100, dtype=int)))
    labels = frame_cut(line, 15.0)
    assert np.bincount(labels).tolist() == [25] * 4
    order = rng.permutation(100)
    shuffled = frame_cut(line[order], 15.0)
    assert {frozenset(order[shuffled == k].tolist()) for k in range(4)} == {
        frozenset(np.flatnonzero(labels == k).tolist()) for k in range(4)}
    offsets = line - line.mean(axis=0)
    assert np.allclose(principal_axis(offsets), principal_axis(offsets[::-1])) and principal_axis(offsets)[0] > 0
    assert frame_cut(np.zeros((6, 2)), 0.0).tolist() == [0] * 6          # no spread: nothing to cut
    # A ring wider than the frame has no long axis to speak of and is still cut until every part fits.
    angle = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    ring = np.rint(np.column_stack((40.0 * np.cos(angle), 40.0 * np.sin(angle))))
    parts = frame_cut(ring, 15.0)
    for part in range(int(parts.max()) + 1):
        members = ring[parts == part]
        assert np.hypot(*(members - members.mean(axis=0)).T).max() <= 15.0
