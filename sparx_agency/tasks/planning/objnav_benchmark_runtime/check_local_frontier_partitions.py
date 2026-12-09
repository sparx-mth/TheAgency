"""Check that the locally designed frontier partitions draw the membership they were measured with, under this interpreter.

A partition's name is one definition: two runs under one name must have
asked about the same groups of cells, on the workstation that surveyed the
rule and in the benchmark worker that flies it -- a different Python, a
NumPy a major version apart, another LAPACK. The published rules are held
to their authors' code (``check_frontier_partition_sources``). The local
ones (``frontier_partitions.LOCAL``) have no upstream, so what is pinned
is their own output: a digest of every group each draws, cell for cell and
in order, on 120 seeded maps of ragged floor.

Run it under the interpreter a campaign will use, from the repository
root::

    python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.check_local_frontier_partitions

It needs NumPy and SciPy and nothing else: no Habitat, model, recording or
network. A mismatch means the rule this interpreter runs is not the rule
that was surveyed (``docs/papers/local-frontier-partitions-20261208``).
After a deliberate change to a rule, ``--print`` shows the digests to pin
-- with the survey run again, since its numbers are the old rule's.

Python 3.8 syntax.
"""
import argparse
import hashlib
import sys

import numpy as np
from scipy.ndimage import binary_dilation

from sparx_agency.core.planning.exploration.frontier_partitions import LOCAL, partition_cells

SEED = 591208
MAPS = 60
RESOLUTIONS_M = (0.1, 0.05)
FREE, WALL, UNKNOWN = 0, 1, 2
_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)

#: ``name -> (groups drawn, SHA-256 of their cells)`` over the seeded maps, pinned 2026-12-08 under
#: Python 3.12 / NumPy 2.4 / SciPy 1.17 and reproduced under Python 3.9 / NumPy 1.26 / SciPy 1.13.
PINNED = {
    'opening_visit': (1108, '3cf5082e30a05e7cea6f49cadf9a2686422623d2dfbd87b215ddb2e53e770fb7'),
    'opening_view': (2107, 'b9b99f064c61cc4ec2f086fe10e96bedf3683e74fe965f647f363501a5f4260f'),
    'body_visit': (1224, 'cb9f42d6c0568780fb7f721399759b409e8611e1ce318bfb145395f1078a90d2'),
}


def seeded_maps():
    """Yield ``(frontier, free, unknown)`` of each seeded map: blocks of floor and stubs of wall in unknown.

    The legacy generator, whose stream is the same under every NumPy.
    """
    rng = np.random.RandomState(SEED)
    for _ in range(MAPS):
        grid = np.full((140, 180), UNKNOWN, dtype=np.int8)
        for _ in range(14):
            row, col = rng.randint(5, 110), rng.randint(5, 140)
            grid[row:row + rng.randint(4, 30), col:col + rng.randint(4, 45)] = FREE
        for _ in range(8):
            row, col = rng.randint(5, 130), rng.randint(5, 170)
            grid[row:row + rng.randint(1, 3), col:col + rng.randint(2, 14)] = WALL
        free, unknown = grid == FREE, grid == UNKNOWN
        yield free & binary_dilation(unknown, structure=_CROSS), free, unknown


def membership_digests(names=LOCAL):
    """``{name: (groups, hex digest)}`` of what each rule draws on the seeded maps, at both resolutions."""
    digests = {name: hashlib.sha256() for name in names}
    groups = {name: 0 for name in names}
    for frontier, free, unknown in seeded_maps():
        for resolution in RESOLUTIONS_M:
            for name in names:
                for rows, cols in partition_cells(name, frontier, free, unknown, resolution):
                    digests[name].update(np.asarray(rows, dtype=np.int64).tobytes())
                    digests[name].update(np.asarray(cols, dtype=np.int64).tobytes())
                    digests[name].update(b'|')
                    groups[name] += 1
    return {name: (groups[name], digests[name].hexdigest()) for name in names}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--print', dest='show', action='store_true', help='Print the digests instead of checking them')
    args = parser.parse_args(argv)
    found = membership_digests()
    if args.show:
        for name in LOCAL:
            print("    %r: (%d, %r)," % (name, found[name][0], found[name][1]))
        return 0
    wrong = [name for name in LOCAL if found[name] != PINNED[name]]
    for name in LOCAL:
        print('%-4s %-14s %5d groups  %s' % ('FAIL' if name in wrong else 'ok', name, found[name][0], found[name][1][:16]))
    print('Python %s, NumPy %s' % (sys.version.split()[0], np.__version__))
    if wrong:
        print('NOT the surveyed rule under this interpreter: %s' % ', '.join(wrong))
        return 1
    print('PASS: %d maps at %d resolutions; every local partition draws its pinned membership.' % (MAPS, len(RESOLUTIONS_M)))
    return 0


if __name__ == '__main__':
    sys.exit(main())



