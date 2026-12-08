"""Partition an existing ObjectNav frontier mask; do not make goals or score them."""

PARTITIONS = ('baseline', 'vlfm_contour', 'apexnav_pca', 'cognav_cc', 'strive_dbscan')


def partition_cells(name, frontier, free, unknown, resolution, *, min_cluster_cells=4, split_sides=True):
    """Yield disjoint (rows, cols) groups on one floor. Only the baseline uses the two overrides."""
    if name not in PARTITIONS:
        raise ValueError('unknown frontier partition %r; choose from %s' % (name, ', '.join(PARTITIONS)))
    if not frontier.any():
        return
    if name == 'vlfm_contour':
        from .vlfm import contour_parts
        yield from contour_parts(free, frontier)
    elif name == 'apexnav_pca':
        from .apexnav import pca_parts
        yield from pca_parts(frontier, resolution)
    elif name == 'strive_dbscan':
        from .strive import dbscan_parts
        yield from dbscan_parts(frontier, resolution)
    elif name == 'cognav_cc':
        from .components import components
        # CogNav_ObjNav@1b23ffb utils/voronoi.py:1065-1074 labels three identical
        # channels with connectivity=2. Area >12 there means >4 distinct XY pixels.
        yield from components(frontier, minimum=5)
    else:
        from sparx_agency.core.mapping.topology.frontier_split import (
            frontier_sides, side_min_cells, side_window_cells, split_by_side)
        from .components import components

        sides = frontier_sides(unknown, side_window_cells(resolution)) if split_sides else None
        for rows, cols in components(frontier, int(min_cluster_cells)):
            if sides is None:
                yield rows, cols
            else:
                yield from split_by_side(rows, cols, sides[rows, cols],
                                         side_min_cells(resolution, int(min_cluster_cells)))
