"""Partition an existing ObjectNav frontier mask; do not make goals or score them."""

#: Rules ported from published ObjectNav systems, beside the method's own (entry 058).
PUBLISHED = ('vlfm_contour', 'apexnav_pca', 'cognav_cc', 'strive_dbscan')
#: Rules designed here for the question a cluster is asked with (entry 059): a reference, ``opening_visit``,
#: and two that each change one thing in it. Defined in ``openings.py``.
LOCAL = ('opening_visit', 'opening_view', 'body_visit')
PARTITIONS = ('baseline',) + PUBLISHED + LOCAL
#: Aliases for the unified 8-variant ablation registry (baseline + 7 candidate blocks).
CLUSTERING_BLOCKS = PARTITIONS
CANDIDATE_BLOCKS = PUBLISHED + LOCAL


def _baseline_parts(frontier, free, unknown, resolution, *, min_cluster_cells=4, split_sides=True):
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


def _vlfm_contour_parts(frontier, free, unknown, resolution, *, min_cluster_cells=4, split_sides=True):
    from .vlfm import contour_parts
    yield from contour_parts(free, frontier)


def _apexnav_pca_parts(frontier, free, unknown, resolution, *, min_cluster_cells=4, split_sides=True):
    from .apexnav import pca_parts
    yield from pca_parts(frontier, resolution)


def _cognav_cc_parts(frontier, free, unknown, resolution, *, min_cluster_cells=4, split_sides=True):
    from .components import components
    # CogNav_ObjNav@1b23ffb utils/voronoi.py:1065-1074 labels three identical
    # channels with connectivity=2. Area >12 there means >4 distinct XY pixels.
    yield from components(frontier, minimum=5)


def _strive_dbscan_parts(frontier, free, unknown, resolution, *, min_cluster_cells=4, split_sides=True):
    from .strive import dbscan_parts
    yield from dbscan_parts(frontier, resolution)


def _make_local_block(rule_name):
    def _local_parts(frontier, free, unknown, resolution, *, min_cluster_cells=4, split_sides=True):
        from .openings import RULES, opening_parts
        frame_m, across = RULES[rule_name]
        yield from opening_parts(frontier, free, unknown, resolution, frame_m=frame_m, across=across)

    _local_parts.__name__ = '_%s_parts' % rule_name
    return _local_parts


#: Unified registry mapping baseline and all 7 candidate clustering blocks to lazy partition callables.
CLUSTERING_REGISTRY = {
    'baseline': _baseline_parts,
    'vlfm_contour': _vlfm_contour_parts,
    'apexnav_pca': _apexnav_pca_parts,
    'cognav_cc': _cognav_cc_parts,
    'strive_dbscan': _strive_dbscan_parts,
    'opening_visit': _make_local_block('opening_visit'),
    'opening_view': _make_local_block('opening_view'),
    'body_visit': _make_local_block('body_visit'),
}


def list_clustering_blocks():
    """Return the canonical ordered tuple of registered clustering block names (baseline + 7 candidates)."""
    return PARTITIONS


def get_clustering_block(name):
    """Look up a registered frontier clustering callable by name, raising ValueError if unknown."""
    if name not in CLUSTERING_REGISTRY:
        raise ValueError('unknown frontier partition %r; choose from %s' % (name, ', '.join(PARTITIONS)))
    return CLUSTERING_REGISTRY[name]


def partition_cells(name, frontier, free, unknown, resolution, *, min_cluster_cells=4, split_sides=True):
    """Yield disjoint (rows, cols) groups on one floor. Only the baseline uses the two overrides."""
    block = get_clustering_block(name)
    if not frontier.any():
        return
    yield from block(frontier, free, unknown, resolution,
                     min_cluster_cells=min_cluster_cells, split_sides=split_sides)