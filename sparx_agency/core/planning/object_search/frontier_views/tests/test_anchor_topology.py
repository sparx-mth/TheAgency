import pytest

from sparx_agency.core.planning.exploration.room_costs import FrontierCluster
from sparx_agency.core.planning.object_search.frontier_views.registry import AnchoredRegistry
from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings
from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan
from sparx_agency.core.planning.object_search.frontier_views.tests.test_nodes import inventory_of


def test_jitter_inside_undiscovered_strip_is_not_a_new_id_but_no_sequence_of_small_steps_can_drag_it():
    plan = Plan().wall(-.1, -.9, 9, -.8).wall(-.1, .8, 9, .9).wall(-.1, -.8, 0, .8)
    r = AnchoredRegistry(LifecycleSettings())
    def update(step, end, floor=0):
        plan.free(0, -.8, end, .8)
        world, inv = inventory_of(plan)
        node, = r.update(world, inv.clusters, floor, step, (.55, .05), .35, distances=inv.distance_m)
        return node
    origin = update(0, 4.)
    jitter = update(1, 4.1)
    assert jitter.node_id == origin.node_id and jitter.anchor_xy == origin.anchor_xy
    successor = jitter
    for step, end in enumerate((4.4, 4.9, 5.4, 5.9, 6.4), 2):
        successor = update(step, end)
        assert successor.node_id == step - 1 and successor.frame_floor == step
        assert r.retirements[0].reason == 'discovered'
    assert update(8, 6.4, floor=1).node_id > successor.node_id
    assert update(9, 6.4).node_id == successor.node_id


def test_reached_residual_cannot_swallow_a_new_edge_within_merge_radius():
    plan = Plan().free(0, -.5, 4, .5)
    reg = AnchoredRegistry(LifecycleSettings())
    def part(x, y):
        rows, cols = plan.cells(x-.1, y-.3, x, y+.3)
        i = len(rows)//2
        return FrontierCluster(len(rows), (int(cols[i]), int(rows[i])), rows, cols)
    original = part(4, 0)
    world = plan.world()
    old, = reg.update(world, [original], 0, 0, (1, 0), .35)
    # A thin intervening wall prevents proximity alone from counting as arrival.
    separate = plan.world()
    ax, ay = separate.world_to_grid(*old.anchor_xy)
    separate.grid[ay, ax-1] = separate.values.occupied
    same, = reg.update(separate, [original], 0, 1, (old.anchor_xy[0]-.2, old.anchor_xy[1]), .35)
    assert same.node_id == old.node_id and not reg.retirements
    plan.free(0, .6, 4.5, 1.4)
    neighbour = part(4.5, 1.)
    for step in (2, 3):
        fresh, = reg.update(plan.world(), [original, neighbour], 0, step, old.anchor_xy, .35)
        assert fresh.node_id == old.node_id + 1 and fresh.goal_cells == (neighbour.cell,)
        assert original.cell in reg.blocked_cells and neighbour.cell not in reg.blocked_cells
        assert fresh.frame_floor == 2
    assert reg.by_id[old.node_id].retired == 2


def test_unchanged_merged_parts_outside_match_radius_still_have_one_birth_identity():
    plan = Plan().free(0, -1.5, 4, 1.5)
    world = plan.world()
    edges = []
    for y in (-.7, .7):
        rows, cols = plan.cells(3.9, y-.21, 4, y+.21)
        j = len(rows)//2
        edges.append(FrontierCluster(len(rows), (int(cols[j]), int(rows[j])), rows, cols))
    reg = AnchoredRegistry(LifecycleSettings())
    for step in (0, 1, 2):
        node, = reg.update(world, edges, 0, step, (1, 0), .35)
        assert node.node_id == 0 and node.parts == 2 and node.size_cells == 8


def test_revealing_the_original_threshold_retires_it_even_if_its_long_flanks_still_border_unknown():
    plan = Plan().free(0, -1.5, 4, 1.5)
    reg = AnchoredRegistry(LifecycleSettings())
    rows, cols = plan.cells(3.9, -1.5, 4, 1.5)
    middle = len(rows)//2
    c = FrontierCluster(len(rows), (int(cols[middle]), int(rows[middle])), rows, cols)
    old, = reg.update(plan.world(), [c], 0, 0, (1, 0), .35)
    # A passage through the centre. Both sides of the original 3 m sweep still touch unknown.
    plan.free(4, -.6, 5, .6)
    world, inv = inventory_of(plan, (1, 0))
    now = reg.update(world, inv.clusters, 0, 1, (1, 0), .35, distances=inv.distance_m)
    assert reg.by_id[old.node_id].reason == 'discovered'
    assert now and all(n.node_id != old.node_id for n in now)


@pytest.mark.parametrize('commitment', ['rigid', 'softened'])
@pytest.mark.parametrize('distance,occluded,depth,retires', [
    (1., False, True, True), (2., False, True, True), (2.5, False, True, False),
    (1.5, True, True, False), (1.5, False, False, False),
])
def test_early_discovery_needs_measured_strip_and_clear_ray(commitment, distance, occluded, depth, retires):
    plan = Plan().free(0, -1.5, 4, 1.5)
    rows, cols = plan.cells(3.9, -1.5, 4, 1.5)
    c = FrontierCluster(len(rows), (int(cols[len(rows)//2]), int(rows[len(rows)//2])), rows, cols)
    reg = AnchoredRegistry(LifecycleSettings(commitment=commitment))
    old, = reg.update(plan.world(), [c], 0, 0, (1, 0), .35)
    track = reg.by_id[old.node_id]
    x, y = old.anchor_xy
    here = (x-distance, y)
    observed, planning = plan.world(), plan.world()
    planning.grid.flat[track.strip] = planning.values.free
    if depth:
        observed.grid.flat[track.strip] = observed.values.free
        observed.grid.flat[track.adjacent[0]] = observed.values.unknown  # a residual depth hole
    if occluded:
        gx, _ = observed.world_to_grid(x-distance/2, y)
        observed.grid[:, gx] = observed.values.occupied
    reg.update(planning, [], 0, 1, here, .35, observed=observed)
    assert (track.reason == 'discovered') == (commitment == 'softened' and retires)


