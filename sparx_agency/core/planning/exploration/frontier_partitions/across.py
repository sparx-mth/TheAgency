"""Which stretches of frontier look at each other across unknown: two sides of one unseen space.

A boundary is drawn where floor meets unknown, so an unseen space with
floor on two sides of it has two boundaries -- the two flanks of the shadow
a piece of furniture casts across a room, the near and the far wall of a
bay, the doorways of two rooms onto one unexplored one. They may be metres
apart and in different rooms; what they share is on their far side. A
visit to either looks into the same space and maps the other's unknown
away, and a model asked what lies behind each is asked one question twice.

The relation is read the way the cells look. From each cell a ray runs
along its facing (:mod:`.facing`) through unknown only. Where it comes out
on another frontier cell the two are a pair. A ray that comes out on a
wall, on floor that is not frontier, or nowhere within reach looks at
nothing, and so:

* neighbours along one wall are not paired -- they look the same way, past
  each other;
* two doorways side by side are not paired, whatever lies behind them;
* a boundary and the wall opposite it are not paired: the wall is seen.

Three rays a cell, the facing and one to either side of it, so a boundary
drawn in steps on the grid is not looked past between two of its cells.

numpy, Python 3.8 syntax; imported only inside
:func:`~sparx_agency.core.planning.exploration.frontier_partitions.partition_cells`.
"""
import numpy as np

#: The half-angle of the fan a cell looks along, in degrees: its facing and a ray this far to either side.
FAN_DEG = 20.0


def facing_pairs(unknown, rows, cols, facing, reach_cells):
    """Pairs of frontier cells one of which, looking along its facing through unknown, comes out on the other.

    Args:
        unknown: ``(H, W)`` bool, True where the grid is unknown.
        rows: Row index of every frontier cell.
        cols: Column index of every cell, same order.
        facing: ``(N, 2)`` unit vectors ``(dx, dy)`` toward the unknown
            each cell borders; a zero row looks nowhere.
        reach_cells: How far a cell looks, in cells.

    Returns:
        ``(P, 2)`` indices into the cells, each pair once with the smaller
        index first.
    """
    height, width = unknown.shape
    count = rows.size
    index = np.full(unknown.shape, -1, dtype=np.int64)
    index[rows, cols] = np.arange(count)
    steps = np.arange(1, int(reach_cells) + 1, dtype=np.float64)
    found = []
    for turn in np.radians((-FAN_DEG, 0.0, FAN_DEG)):
        dx = facing[:, 0] * np.cos(turn) - facing[:, 1] * np.sin(turn)
        dy = facing[:, 0] * np.sin(turn) + facing[:, 1] * np.cos(turn)
        x = np.rint(cols[:, None] + dx[:, None] * steps[None, :]).astype(np.int64)
        y = np.rint(rows[:, None] + dy[:, None] * steps[None, :]).astype(np.int64)
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        dark = np.zeros(x.shape, dtype=bool)
        dark[inside] = unknown[y[inside], x[inside]]
        # The first cell along the ray that is not unknown: where the look ends, if it ends within reach.
        ends = ~dark
        last = ends.argmax(axis=1)
        looker = np.flatnonzero(ends.any(axis=1) & inside[np.arange(count), last])
        seen = index[y[looker, last[looker]], x[looker, last[looker]]]
        met = (seen >= 0) & (seen != looker)
        found.append(np.column_stack((np.minimum(looker[met], seen[met]), np.maximum(looker[met], seen[met]))))
    pairs = np.concatenate(found) if found else np.zeros((0, 2), dtype=np.int64)
    return np.unique(pairs, axis=0) if len(pairs) else pairs

