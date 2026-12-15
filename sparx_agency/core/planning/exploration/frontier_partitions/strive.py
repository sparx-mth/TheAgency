"""STRIVE edge segments, not STRIVE's later room/visibility-clique viewpoints.

See igzat1no/STRIVE@1872d73, mapper_with_process_obs.py:2284-2318. The
upstream projects to a common height before calling Open3D; z translation
does not affect the Euclidean distances. No STRIVE source is vendored.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def dbscan_parts(frontier, resolution):
    """DBSCAN(eps=0.30 m, min_points=3), with Open3D's strict radius test.

    A core point has at least two *other* neighbours. In a connected radius
    component of size >=3, every non-core point is a leaf adjacent to a core;
    no leaf can belong to two clusters. Thus exactly these components survive.
    This equivalence is specific to min_points=3 (self counts); do not generalize it.
    """
    cols, rows = np.nonzero(frontier.T)
    if rows.size < 3:
        return
    xy = np.column_stack((cols, rows)) * resolution
    a, b = cKDTree(xy).query_pairs(0.3, output_type='ndarray').T
    inside = np.sum((xy[a] - xy[b]) ** 2, axis=1) < 0.3 ** 2
    graph = coo_matrix((np.ones(inside.sum(), dtype=bool), (a[inside], b[inside])), shape=(len(rows), len(rows)))
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind='stable')
    for indices in np.split(order, 1 + np.flatnonzero(np.diff(labels[order]))):
        if indices.size >= 3:
            yield rows[indices], cols[indices]
