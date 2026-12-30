"""Cut a group of frontier cells wider than a frame into the fewest even parts that fit one.

A group is asked about with a box drawn round it in a picture and is given
one standing cell. Linking is transitive, and a boundary can run on for ten
metres -- along a room, round its corner, round the next room. A box round
that is no question, and most of it lies out of reach of the one point that
stands for it. So a group wider than the frame is cut along its long axis.

**The fewest parts, evenly.** Halving at the mean until every part fits
leaves parts between a half and the whole of the size allowed, and so asks
up to twice the questions needed: ApexNav's split cuts ten metres of wall
into eight parts where four fit. Here a group is cut into as few equal
slabs as can each fit, and a slab that still does not -- a horseshoe, a
ring -- is cut again along its own axis.

**Not at the corners.** Moving each cut to the nearest turn of the
boundary, so that a part looks one way, was built and measured before it
was removed (2026-12-08). It changed how well the parts' facing agreed by
less than a hundredth, in one direction with one frame and the other with
the other, and the uneven parts it made left more cells far from their
standing cell. On a real map a boundary is ragged, and a corner is seldom
where a cut can go. The numbers are in
``docs/papers/local-frontier-partitions-20261208/SUMMARY.md``; do not add
it back without new ones.

numpy, Python 3.8 syntax; imported only inside
:func:`~sparx_agency.core.planning.exploration.frontier_partitions.partition_cells`.
"""
import numpy as np


def principal_axis(offsets):
    """The unit direction of greatest spread of centred ``(N, 2)`` points, with a fixed sign.

    ``eigh`` may return either sign, and which one decides the side a cell
    lying exactly on a cut falls on. The largest component is made positive
    so the answer does not depend on the LAPACK build.
    """
    _, axes = np.linalg.eigh(offsets.T @ offsets)
    axis = axes[:, -1]
    return axis if axis[int(np.argmax(np.abs(axis)))] > 0 else -axis


def frame_cut(xy, radius_cells):
    """Label cells so that each label's cells lie within ``radius_cells`` of their own centre.

    Args:
        xy: ``(N, 2)`` cells of one group.
        radius_cells: Half the width of the frame, in cells.

    Returns:
        ``(N,)`` labels from zero. One label when the group already fits.
    """
    xy = np.asarray(xy, dtype=np.float64)
    labels = np.zeros(len(xy), dtype=np.int64)
    pending, used = [np.arange(len(xy))], 1
    while pending:
        members = pending.pop()
        offsets = xy[members] - xy[members].mean(axis=0)
        if np.hypot(offsets[:, 0], offsets[:, 1]).max() <= radius_cells:
            continue
        along = offsets @ principal_axis(offsets)
        along = along - along.min()
        span = float(along.max())
        if span <= 1e-9:
            continue  # no spread along its own long axis: nothing a cut could separate
        # Both ends of the axis hold a cell, so the first and the last slab are never empty and every part is
        # smaller than the group it was cut from.
        slabs = max(2, int(np.ceil(span / (2.0 * radius_cells))))
        slab = np.minimum(slabs - 1, (along / span * slabs).astype(np.int64))
        for number in range(slabs):
            inside = members[slab == number]
            if not inside.size:
                continue
            if number:
                labels[inside] = used
                used += 1
            pending.append(inside)
    return labels


