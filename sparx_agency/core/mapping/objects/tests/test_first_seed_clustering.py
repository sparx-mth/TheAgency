import numpy as np

from sparx_agency.core.mapping.objects.pointcloud_fusion.clustering import largest_dbscan_cluster


def test_open3d_cluster_ties_and_shared_border_follow_first_seed_not_grid_order_or_distance():
    xs = [2.4] * 5 + [1.6] + [-0.9] * 5 + [0.0]
    pts = np.zeros((len(xs) + 1, 3))
    pts[:-1, 0] = xs
    # The border is closer to the later seed at x=0, but both clusters can reach it.
    pts[-1, 0] = 0.7
    assert np.array_equal(largest_dbscan_cluster(pts, 1, 5, first_seed=True), pts[[0, 1, 2, 3, 4, 5, -1]])
    assert np.array_equal(largest_dbscan_cluster(pts[:-1], 1, 5, first_seed=True), pts[:6])
