"""Which frontier cells are close enough, with nothing known standing between them, to be one stretch of boundary.

Eight-connectivity asks whether two cells touch. A robot asks whether it
could pass between them: two boundaries a body cannot get between are one
opening however the map drew them -- the two flanks of the shadow behind a
column, the two edges of the sliver of floor seen through a doorway, a
boundary broken by a missing depth sample. A wall between two cells is the
opposite case, and the one thing a distance alone cannot see.

Cells are ``(x, y)`` grid coordinates, ``xy[:, 0]`` the column. numpy and
scipy, Python 3.8 syntax; imported only inside
:func:`~sparx_agency.core.planning.exploration.frontier_partitions.partition_cells`.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def clear_between(blocked, xy, pairs):
    """Whether the straight segment between each pair of cells crosses nothing ``blocked``.

    Sampled twice a cell along the longest segment and rounded to cells,
    endpoints included. A diagonal step between two blocked cells that
    touch only at their corners is a crossing: a wall drawn one cell thick
    on the diagonal is still a wall.

    Args:
        blocked: ``(H, W)`` bool, True where a segment may not pass.
        xy: ``(N, 2)`` integer cells, in bounds.
        pairs: ``(P, 2)`` indices into ``xy``.

    Returns:
        ``(P,)`` bool.
    """
    if not len(pairs):
        return np.zeros(0, dtype=bool)
    start, end = xy[pairs[:, 0]], xy[pairs[:, 1]]
    longest = int(np.abs(end - start).max())
    fractions = np.linspace(0.0, 1.0, 2 * longest + 1)[None, :, None]
    points = np.rint(start[:, None, :] + (end - start)[:, None, :] * fractions).astype(np.int64)
    x, y = points[..., 0], points[..., 1]
    crossed = blocked[y, x].any(axis=1)
    diagonal = (x[:, 1:] != x[:, :-1]) & (y[:, 1:] != y[:, :-1])
    squeezed = diagonal & blocked[y[:, :-1], x[:, 1:]] & blocked[y[:, 1:], x[:, :-1]]
    return ~(crossed | squeezed.any(axis=1))


def linked_pairs(xy, blocked, radius_cells):
    """Every pair of cells within ``radius_cells`` of each other with nothing ``blocked`` between them.

    Args:
        xy: ``(N, 2)`` integer cells.
        blocked: ``(H, W)`` bool, True where a link may not pass.
        radius_cells: Farthest two linked cells may lie apart, in cells.

    Returns:
        ``(P, 2)`` indices into ``xy``, each pair once with the smaller index first.
    """
    pairs = cKDTree(xy).query_pairs(float(radius_cells) + 1e-9, output_type='ndarray')
    return pairs[clear_between(blocked, xy, pairs)]


def linked_groups(pairs, count):
    """The connected groups of ``count`` cells under ``pairs``: an ``(N,)`` label per cell, numbered from zero."""
    ends = (pairs[:, 0], pairs[:, 1]) if len(pairs) else (np.zeros(0, dtype=np.int64),) * 2
    graph = coo_matrix((np.ones(len(pairs), dtype=bool), ends), shape=(count, count))
    return connected_components(graph, directed=False)[1]


def members(labels):
    """The index array of each label's cells, labels ascending and the cells of each in their given order."""
    order = np.argsort(labels, kind='stable')
    return np.split(order, 1 + np.flatnonzero(np.diff(labels[order])))


