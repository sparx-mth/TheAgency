"""The locally designed partitions: frontier joined into the places a picture shows, then cut to a frame.

Designed here (2026-12-08), not ported. The published rules beside these
each answer a question about the boundary's own shape -- is it one
uninterrupted run, is it too long, are its samples dense enough. None asks
what a cluster is for: one picture, with a box round the cluster, shown to
a model that is asked what lies behind it, and one standing cell the robot
is sent to. Read that way a frontier map makes two kinds of mistake, and a
rule here is one step against each.

**Joined: what a body cannot pass between is one opening.** The shadow
behind a column is a sliver of unknown with a boundary down each flank; the
floor seen through a doorway is a sliver of floor with a boundary down each
edge. Either way the map draws two boundaries, a picture shows one place,
and a model asked twice gives one answer twice -- which an order that
treats its nodes as independent then counts twice. Cells within
:data:`~.scales.JOIN_M` of each other with nothing known between them are
linked (:mod:`.links`). A wall between two cells is never crossed, so two
doorways a hand apart stay two. A stretch the links hold together for less
than :data:`~.scales.FLOOR_M` is no opening and is left out, here, on the
boundary, before anything is read from the far side of it.

**Cut: what is wider than the frame is more than one question.** What the
links connect can run on for ten metres. It is cut into the fewest even
parts that fit the frame (:mod:`.frame_cut`); a fragment a cut leaves under
the floor joins the part it hangs on (:mod:`.fragments`).

Three rules are made of these two steps. The first is the reference; each
of the others changes one thing in it, so that a difference between two
runs has one cause:

==================  ==================================  =======================
``opening_visit``   joined along the boundary           cut to a visit, 5 m
``opening_view``    joined along the boundary           cut to a view, 3 m
``body_visit``      ... and across unknown              cut to a visit, 5 m
==================  ==================================  =======================

* **The frame** is the one number that decides how many questions a map
  holds: boundary length over frame width. A view (:data:`~.scales.VIEW_M`)
  keeps every cell within a metre and a half of its cluster's centre, and
  asks more questions than the baseline's nodes do; a visit
  (:data:`~.scales.VISIT_M`) keeps every cell within half the depth
  camera's range, and asks fewer. Which of the two finds a target sooner
  is the comparison these names exist for.
* **Across unknown** (:mod:`.across`) joins stretches that look at each
  other over unseen space: the flanks of a shadow wider than a passage, two
  rooms that each see one side of an unexplored third. They are different
  places to stand and one place to ask about. A cluster's cells then need
  not touch, nor lie in one room, and it still has one standing cell -- the
  reading the baseline's split by side was written against (one goal per
  way in), kept apart under its own name so the two can be compared.

What was measured of each on recorded maps and routes, and what was not,
is in ``docs/papers/local-frontier-partitions-20261208``.

A rule sees the frontier, the free and the unknown masks and nothing else:
no pose, no picture, no target.

numpy and scipy, Python 3.8 syntax; imported only inside
:func:`~sparx_agency.core.planning.exploration.frontier_partitions.partition_cells`.
"""
import numpy as np

from .across import facing_pairs
from .facing import face_normals
from .fragments import parts_in_order, settle_fragments
from .frame_cut import frame_cut
from .links import linked_groups, linked_pairs, members
from .scales import FLOOR_M, JOIN_M, SMOOTH_M, VIEW_M, VISIT_M, cells

#: ``name -> (frame in metres, joined across unknown too)``.
RULES = {'opening_visit': (VISIT_M, False), 'opening_view': (VIEW_M, False), 'body_visit': (VISIT_M, True)}


def opening_parts(frontier, free, unknown, resolution, *, frame_m, across=False):
    """Yield disjoint ``(rows, cols)`` groups of ``frontier``: one per opening, or body, no wider than the frame.

    Args:
        frontier: ``(H, W)`` bool, the frontier cells to group.
        free: ``(H, W)`` bool, True on known floor.
        unknown: ``(H, W)`` bool, True where nothing is known.
        resolution: Metres per cell.
        frame_m: The widest group one question is asked about. Also how far
            a stretch looks across unknown for another, when ``across``.
        across: Join stretches that look at each other across unknown.

    Yields:
        ``(rows, cols)`` index arrays, cells in raster order, groups by
        their first cell. A cell of a stretch too short to pass is in none.
    """
    rows, cols = np.nonzero(frontier)
    if not rows.size:
        return
    floor = cells(FLOOR_M, resolution)
    where = np.column_stack((cols, rows))
    joined = linked_pairs(where, ~(free | unknown), JOIN_M / resolution)
    stretch = linked_groups(joined, rows.size)
    kept = np.flatnonzero(np.bincount(stretch)[stretch] >= floor)
    if not kept.size:
        return
    renumber = np.full(rows.size, -1, dtype=np.int64)
    renumber[kept] = np.arange(kept.size)
    joined = renumber[joined]
    joined = joined[(joined >= 0).all(axis=1)]
    rows, cols, where = rows[kept], cols[kept], where[kept]
    links = joined
    if across:
        facing = face_normals(unknown, rows, cols, SMOOTH_M / resolution)
        links = np.concatenate((joined, facing_pairs(unknown, rows, cols, facing, cells(frame_m, resolution))))
    group = linked_groups(links, rows.size)
    part = np.zeros(rows.size, dtype=np.int64)
    for inside in members(group):
        part[inside] = frame_cut(where[inside], 0.5 * frame_m / resolution)
    # A cut can leave a part in two pieces (the tips of a horseshoe): a part is what its own links still connect.
    whole = links[part[links[:, 0]] == part[links[:, 1]]]
    # A fragment is folded along the boundary only. A link across unknown makes two stretches one body; it must
    # not carry a few stray cells into a part on the far side of five metres of unknown, and widen it past the frame.
    yield from parts_in_order(settle_fragments(linked_groups(whole, rows.size), joined, floor), rows, cols)



