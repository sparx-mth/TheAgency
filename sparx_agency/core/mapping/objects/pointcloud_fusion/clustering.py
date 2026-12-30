"""DBSCAN's largest cluster, exact, on scipy alone.

PIGEON cleans every detection cloud with cuML's DBSCAN (``eps`` 0.2 m,
``min_samples`` 100) and keeps the largest cluster
(``geometry_utils_gpu.dbscan``): the object, without the wall behind it that
the mask's edge let through. The interpreter the method runs in has neither
cuML nor scikit-learn, so the same definition is computed here:

1. A point is a **core** point when at least ``min_samples`` points, itself
   included, lie within ``eps`` of it (a k-d tree count).
2. Core points no more than ``eps`` apart belong to one cluster. That is a
   connected-components problem on a graph with up to millions of edges for
   a compact cloud, so the edges are never listed. Core points are binned
   into cells of edge ``eps / (2 * sqrt(3))``: two points in the same cell or
   in cells that touch (faces, edges or corners) are at most ``eps`` apart,
   so touching occupied cells are one cluster by construction. Points in
   cells that do not touch can still be within ``eps`` only when the cells
   lie no more than four apart; only the points of such "interface" cells
   between two different components are compared pairwise.
3. A non-core point within ``eps`` of a core point joins that point's cluster
   (the nearest one, where scikit-learn takes the first it visits; the two
   differ only for a border point between two clusters).

The largest cluster is returned, border points included.

numpy and scipy; Python 3.8 syntax.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

#: Cells this far apart (Chebyshev) can still hold two points within ``eps``: (k - 1) * cell <= eps.
_REACH_CELLS = 4
#: Above this many cells the binning grid is not allocated and the pairs are listed instead.
_MAX_GRID_CELLS = 16_000_000
_FULL = np.ones((3, 3, 3), dtype=bool)


def largest_dbscan_cluster(points, eps_m: float = 0.2, min_samples: int = 100, *, first_seed=False) -> np.ndarray:
    """The points of the largest DBSCAN cluster of ``points``.

    Args:
        points: ``(N, 3)`` coordinates, metres.
        eps_m: Neighbourhood radius (inclusive).
        min_samples: Points within ``eps_m`` of a point, itself included, that make it a core point.
        first_seed: Use Open3D's first core seed instead of nearest-core border ownership.

    Returns:
        ``(M, 3)`` rows of ``points``, in their original order; ``(0, 3)``
        when no point is a core point.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < int(min_samples):
        return pts[:0]
    tree = cKDTree(pts)
    core = tree.query_ball_point(pts, float(eps_m), return_length=True) >= int(min_samples)
    if not core.any():
        return pts[:0]
    labels = np.full(len(pts), -1, dtype=np.int64)
    core_labels = eps_components(pts[core], eps_m)
    if first_seed:
        # Open3D visits seeds in input order. Grid component numbers need
        # not have that order, even when two components have the same size.
        _, starts, inverse = np.unique(core_labels, return_index=True, return_inverse=True)
        core_labels = np.argsort(np.argsort(starts))[inverse.reshape(-1)]
    labels[core] = core_labels
    border = np.flatnonzero(~core)
    if first_seed and len(border):
        neighbors = cKDTree(pts[core]).query_ball_point(pts[border], float(eps_m))
        for i, ids in zip(border, neighbors):  # non-core lists have fewer than min_samples neighbors
            if len(ids):
                labels[i] = core_labels[ids].min()
    elif len(border):
        # ``distance_upper_bound`` is exclusive; the neighbourhood is inclusive.
        distance, nearest = cKDTree(pts[core]).query(pts[border], k=1,
                                                     distance_upper_bound=np.nextafter(float(eps_m), np.inf))
        found = np.isfinite(distance)
        labels[border[found]] = core_labels[nearest[found]]
    sizes = np.bincount(labels[labels >= 0])
    return pts[labels == int(np.argmax(sizes))]


def eps_components(points: np.ndarray, eps_m: float) -> np.ndarray:
    """Component label of every point under "no more than ``eps_m`` apart", exactly (see the module docstring)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros(0, dtype=np.int64)
    cell = float(eps_m) / (2.0 * math.sqrt(3.0))
    index = np.floor(pts / cell).astype(np.int64)
    index -= index.min(axis=0)
    shape = tuple(int(v) for v in index.max(axis=0) + 1)
    if int(np.prod(shape, dtype=np.float64)) > _MAX_GRID_CELLS:
        return _pair_components(pts, np.arange(len(pts)), eps_m)
    grid = np.zeros(shape, dtype=bool)
    grid[index[:, 0], index[:, 1], index[:, 2]] = True
    cells, count = ndimage.label(grid, structure=_FULL)
    labels = cells[index[:, 0], index[:, 1], index[:, 2]].astype(np.int64) - 1
    if count < 2:
        return labels
    # An interface cell has a cell of ANOTHER component within reach: its window holds two distinct labels.
    window = 2 * _REACH_CELLS + 1
    highest = ndimage.maximum_filter(cells, size=window, mode="constant", cval=0)
    lowest = -ndimage.maximum_filter(np.where(cells > 0, -cells, -(count + 1)), size=window,
                                     mode="constant", cval=-(count + 1))
    interface = (cells > 0) & (highest != lowest)
    near = interface[index[:, 0], index[:, 1], index[:, 2]]
    if not near.any():
        return labels
    return _pair_components(pts[near], labels[near], eps_m, labels, count)


def _pair_components(points: np.ndarray, start: np.ndarray, eps_m: float, labels=None, count=None) -> np.ndarray:
    """Join the components that a pair of ``points`` no more than ``eps_m`` apart bridges.

    ``start`` is each point's component so far. With ``labels`` (every
    point's component, not just these) the joined labelling of all points is
    returned; without it, ``points`` are all the points there are.
    """
    start = np.asarray(start, dtype=np.int64)
    if labels is None:
        labels, count = start, len(start)
    pairs = cKDTree(points).query_pairs(float(eps_m), output_type="ndarray")
    if not len(pairs):
        return labels
    a, b = start[pairs[:, 0]], start[pairs[:, 1]]
    bridge = a != b
    if not bridge.any():
        return labels
    graph = coo_matrix((np.ones(int(bridge.sum()), dtype=np.int8), (a[bridge], b[bridge])), shape=(count, count))
    _, joined = connected_components(graph, directed=False)
    return joined[labels].astype(np.int64)
