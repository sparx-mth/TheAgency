"""Contracts for reusable frontier geometry and the search package split."""
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

from sparx_agency.core.planning.environment import (
    OccupancyGrid2D,
    OccupancyGrid2DParams,
    OccupancyValues,
)
from sparx_agency.core.planning.exploration import frontier


class GeometrySettings(NamedTuple):
    strip_m: float = 0.3
    discovery_range_m: float = 2.0
    discovered_share: float = 0.75
    partition: str = 'baseline'
    softened: bool = False


@pytest.fixture
def hallway():
    grid = np.full((20, 50), 100, dtype=np.int8)
    grid[5:15, 1:35] = 0
    grid[5:15, 35:] = -1
    return OccupancyGrid2D(grid, OccupancyGrid2DParams(0.1, 0, 0, 'world'),
                           values=OccupancyValues(free=0, occupied=100, unknown=-1))


def test_geometry_import_is_independent_of_object_search():
    subprocess.run([sys.executable, '-c', '''
import sys
from sparx_agency.core.planning.exploration.frontier import AnchoredRegistry, frontier_clusters
for package in ('sparx_agency.core.planning.object_search', 'sparx_agency.core.inference'):
    assert package not in sys.modules, package
'''], cwd=Path(__file__).resolve().parents[1], check=True)


def test_cluster_is_input_and_track_is_persistent_per_floor(hallway):
    mask = np.ones_like(hallway.grid, dtype=bool)
    boundary, free, _ = frontier.frontier_mask(hallway, mask)
    assert np.count_nonzero(boundary) == 10
    assert boundary[5:15, 34].all()
    ids = np.where(free, np.arange(free.size).reshape(free.shape), -1)
    registry = frontier.AnchoredRegistry(GeometrySettings(), first_id=7)
    for step, floor_id in enumerate((0, 1, 0)):
        cluster, = frontier.frontier_clusters(hallway, mask, ids)
        assert isinstance(cluster, frontier.FrontierCluster)
        node, = registry.update(hallway, [cluster], floor_id, step, (1., 1.), 0.35)
        assert isinstance(node, frontier.FrontierNode)
        assert node.node_id == 7 + floor_id
        floor = registry.floors[floor_id]
        assert isinstance(floor, frontier.Floor)
        track = floor.tracks[node.node_id]
        assert isinstance(track, frontier.Track)
        assert track is registry.by_id[node.node_id]
        assert track.born == floor_id


def test_unreachable_cluster_has_no_representative(hallway):
    mask = np.ones_like(hallway.grid, dtype=bool)
    assert frontier.frontier_clusters(hallway, mask, np.full(mask.shape, -1)) == []


def test_legacy_imports_share_canonical_types():
    from sparx_agency.core.planning.exploration import room_costs
    from sparx_agency.core.planning.object_search import frontier_search, frontier_views
    from sparx_agency.core.planning.object_search.frontier_views.search import (
        FrontierSearch,
    )

    assert room_costs.FrontierCluster is frontier.FrontierCluster
    assert room_costs.frontier_clusters is frontier.frontier_clusters
    assert frontier_views.AnchoredRegistry is frontier.AnchoredRegistry
    assert frontier_views.NodeSettings is frontier.NodeSettings
    assert frontier_views.ScoreLedger is frontier_search.ScoreLedger
    assert frontier_views.LifecycleSettings is frontier_search.LifecycleSettings
    assert FrontierSearch is frontier_search.FrontierSearch

