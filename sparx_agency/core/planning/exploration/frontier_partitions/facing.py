"""Which way a frontier cell looks: from its floor toward the unknown it borders.

Read from the cell's own four neighbours, not from the unknown in a window
round it. Unknown is everything unobserved, the far side of every seen wall
included, so a window at the end of a boundary that meets a wall points
half at the room beyond the wall -- where the cell does not look.

The smoothing takes only neighbours that face the same half-plane: the two
flanks of a sliver of unknown face each other, and averaged they would
cancel into no direction at all.

numpy and scipy, Python 3.8 syntax; imported only inside
:func:`~sparx_agency.core.planning.exploration.frontier_partitions.partition_cells`.
"""
import numpy as np
from scipy.spatial import cKDTree

#: The four faces of a cell as ``(dx, dy)``; ``dy`` grows with the row index.
FACES = ((1, 0), (-1, 0), (0, 1), (0, -1))


def face_normals(unknown, rows, cols, smooth_cells):
    """Unit vectors ``(dx, dy)`` from each frontier cell toward the unknown it borders.

    Args:
        unknown: ``(H, W)`` bool, True where the grid is unknown.
        rows: Row index of every frontier cell.
        cols: Column index of every cell, same order.
        smooth_cells: Radius, in cells, over which agreeing neighbours are
            averaged in: a staircase along a diagonal boundary reads as the
            diagonal, not as its steps.

    Returns:
        ``(N, 2)`` float. A zero row is a cell with no direction: its
        unknown faces cancel (a one-cell tongue of floor), or it has none.
    """
    height, width = unknown.shape
    face = np.zeros((rows.size, 2), dtype=np.float64)
    for dx, dy in FACES:
        x, y = cols + dx, rows + dy
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        dark = np.zeros(rows.size, dtype=bool)
        dark[inside] = unknown[y[inside], x[inside]]
        face[dark] += (dx, dy)
    total = face.copy()
    if rows.size > 1 and smooth_cells > 0:
        pairs = cKDTree(np.column_stack((cols, rows))).query_pairs(float(smooth_cells) + 1e-9, output_type='ndarray')
        first, second = pairs[:, 0], pairs[:, 1]
        agree = np.einsum('ij,ij->i', face[first], face[second]) > 0
        np.add.at(total, first[agree], face[second[agree]])
        np.add.at(total, second[agree], face[first[agree]])
    length = np.hypot(total[:, 0], total[:, 1])
    normals = np.zeros_like(total)
    decided = length > 1e-9
    normals[decided] = total[decided] / length[decided, None]
    return normals

