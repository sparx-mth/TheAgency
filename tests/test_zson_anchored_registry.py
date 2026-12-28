import pytest

from sparx_agency.core.planning.exploration.room_costs import FrontierCluster
from sparx_agency.core.planning.object_search.frontier_views.registry import AnchoredRegistry
from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings
from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan


@pytest.fixture
def doorway():
    plan = Plan().free(0, -0.5, 4, 0.5)
    rows, cols = plan.cells(3.9, -0.3, 4, 0.3)
    mid = len(rows) // 2
    edge = FrontierCluster(len(rows), (int(cols[mid]), int(rows[mid])), rows, cols)
    registry = AnchoredRegistry(LifecycleSettings(), first_id=7)
    world = plan.world()

    def observe(step, floor=0, here=(1, 0), visible=True):
        return list(registry.update(world, [edge] if visible else [], floor, step, here, 0.35))

    return registry, observe


def test_missing_cluster_is_not_discovery(doorway):
    registry, observe = doorway
    first, = observe(0)
    assert observe(1, visible=False) == []
    assert not registry.retirements
    again, = observe(2)
    assert first.node_id == again.node_id == 7
    assert again.anchor_xy == first.anchor_xy


def test_same_coordinates_on_another_floor_get_a_different_id(doorway):
    _, observe = doorway
    downstairs, = observe(0)
    upstairs, = observe(1, floor=1)
    returned, = observe(2)
    assert downstairs.node_id != upstairs.node_id
    assert returned.node_id == downstairs.node_id


def test_arrival_retires_once_and_suppresses_residual_edge(doorway):
    registry, observe = doorway
    node, = observe(0)
    assert observe(1, here=node.anchor_xy) == []
    event, = registry.retirements
    assert event.birth.node_id == node.node_id
    assert event.reason == 'reached'
    assert observe(2) == []
    assert not registry.retirements
    assert registry.by_id[node.node_id].retired == 1
