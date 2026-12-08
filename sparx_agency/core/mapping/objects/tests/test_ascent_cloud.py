import math

import numpy as np
import pytest

from sparx_agency.core.mapping.objects.ascent_cloud import AscentCloud
from sparx_agency.core.mapping.objects.pointcloud_fusion.clustering import largest_dbscan_cluster


ORIGIN = np.zeros(3)


def add(cloud, points, provisional=False, origin=ORIGIN):
    points = np.asarray(points, dtype=float)
    return cloud.add(points, np.broadcast_to(provisional, len(points)), np.asarray(origin))


def test_first_sighting_uses_3d_camera_range_in_metres_not_world_origin():
    cloud = AscentCloud()
    camera = np.array([10, -5, 0.88])
    assert not add(cloud, [(10.99, -5, 0.88)], origin=camera)
    assert add(cloud, [(11, -5, 0.88)], origin=camera)
    assert add(cloud, [(11, -5, 0.88)], origin=np.array([10.2, -5, 0.88])), "a repeat can refine at 0.8 m"
    assert not add(cloud, [(11, -5, 0.88)], origin=np.array([10.5, -5, 0.88]))


def test_cone_prunes_only_old_provisional_groups_and_keeps_a_redetection():
    cloud = AscentCloud()
    add(cloud, [(4, 0, 0), (5, 0, 0)], True)
    add(cloud, [(3, 3, 0)], True)
    add(cloud, [(5, 1, 0)], False)
    ids = tuple(cloud.provisional)
    camera = np.array([1.5, 0, 0])
    cloud.prune(ids, camera, math.pi, math.pi / 2, 5)
    assert tuple(cloud.provisional) == ids, "behind the camera"
    add(cloud, [(4, 0, 0)], True, origin=camera)
    cloud.prune(ids, camera, 0, math.pi / 2, 5)
    assert [len(g) for g in cloud.provisional.values()] == [1, 1]
    assert ids[0] not in cloud.provisional and ids[1] in cloud.provisional
    assert cloud.select(camera)[0] == (5, 1), "confirmed points take priority even over nearer provisional points"


def test_navigation_hysteresis_does_not_quantize_the_stop_measure():
    c = AscentCloud()
    add(c, [(3, 0, 0)])
    assert c.select(ORIGIN)[0] == (3, 0)
    add(c, [(2.6, 0, 0)])
    assert c.select(ORIGIN) == ((3, 0), 2.6)
    assert c.select(np.array([1, 0, 0]))[0] == (2.6, 0), "nearby: a 40 cm shift matters"
    add(c, [(2.55, 0, 0)])
    assert c.select(np.array([2, 0, 0]))[0] == (2.6, 0)
    assert c.select(np.array([2, 0, 0]))[1] == pytest.approx(0.55)
    # Off-plane point is nearest in XY, but the terminal distance is XY of the 3-D nearest point.
    add(c, [(2.25, 0, 2)])
    assert c.select(np.array([2, 0, 0]))[1] == pytest.approx(0.55)


def test_timeout_or_veto_disables_all_marked_cells_not_a_ball_about_one_goal():
    c = AscentCloud()
    add(c, [(2, 0, 0), (4, 1, 0)])
    add(c, [(1.5, 0, 0)], True)
    c.prune(tuple(c.provisional), ORIGIN, 0, math.pi / 2, 5)
    assert not c.provisional
    c.suppress()
    assert len(c.disabled) == 3 and not c.marked and c.select(ORIGIN) is None
    assert not add(c, [(1.5, 0, 1), (2.01, 0, 0), (4, 1, 0)])
    assert add(c, [(2.05, 0, 0)]), "neighboring unmarked 5 cm cell is not banned"


def test_open3d_cluster_ties_and_shared_border_follow_first_seed_not_grid_order_or_distance():
    xs = [2.4] * 5 + [1.6] + [-0.9] * 5 + [0.0]
    pts = np.zeros((len(xs) + 1, 3))
    pts[:-1, 0] = xs
    # The border is closer to the later seed at x=0, but both clusters can reach it.
    pts[-1, 0] = 0.7
    assert np.array_equal(largest_dbscan_cluster(pts, 1, 5, first_seed=True), pts[[0, 1, 2, 3, 4, 5, -1]])
    assert np.array_equal(largest_dbscan_cluster(pts[:-1], 1, 5, first_seed=True), pts[:6])
