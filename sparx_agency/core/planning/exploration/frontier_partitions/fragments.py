"""What a cut or a size floor leaves too small to ask about: folded into the neighbour it belongs to, or dropped.

A part under the floor is no question of its own -- a gap a body cannot
pass is no way anywhere -- but its cells are still boundary. Dropping a
fragment that hangs on a larger part would shorten that part's box in the
picture and leave its end of the boundary unwatched, so a fragment joins
the part it shares the most links with. One that touches no part large
enough to keep is noise, and is left out.

numpy, Python 3.8 syntax; imported only inside
:func:`~sparx_agency.core.planning.exploration.frontier_partitions.partition_cells`.
"""
import numpy as np


def settle_fragments(labels, pairs, floor):
    """``labels`` with every part under ``floor`` cells folded into a linked part that is not, else marked ``-1``.

    Args:
        labels: ``(N,)`` non-negative part label per cell.
        pairs: ``(P, 2)`` links between cells (:func:`~.links.linked_pairs`).
        floor: Fewest cells a part needs to stand alone.

    Returns:
        ``(N,)`` labels; ``-1`` where a cell belongs to nothing kept. A
        fragment goes to the part it has the most links to, the larger of
        two equally linked, the lower label of two equally large.
    """
    labels = np.array(labels, dtype=np.int64)
    sizes = np.bincount(labels)
    small = sizes[labels] < floor
    if small.any() and not small.all() and len(pairs):
        source = np.concatenate((pairs[:, 0], pairs[:, 1]))
        target = np.concatenate((pairs[:, 1], pairs[:, 0]))
        hangs = small[source] & ~small[target]
        fragment, keeper = labels[source[hangs]], labels[target[hangs]]
        if fragment.size:
            width = int(sizes.size)
            keys, links = np.unique(fragment * width + keeper, return_counts=True)
            fragment, keeper = np.divmod(keys, width)
            order = np.lexsort((keeper, -sizes[keeper], -links, fragment))
            fragment, keeper = fragment[order], keeper[order]
            first = np.concatenate(([True], fragment[1:] != fragment[:-1]))
            home = np.arange(width)
            home[fragment[first]] = keeper[first]
            labels = home[labels]
    sizes = np.bincount(labels, minlength=1)
    labels[sizes[labels] < floor] = -1
    return labels


def parts_in_order(labels, rows, cols):
    """``(rows, cols)`` of each kept part, parts ordered by their first cell in the order the cells were given."""
    kept = np.flatnonzero(labels >= 0)
    if not kept.size:
        return
    _, first = np.unique(labels[kept], return_index=True)
    for label in labels[kept][np.sort(first)]:
        index = np.flatnonzero(labels == label)
        yield rows[index], cols[index]

