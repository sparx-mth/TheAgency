"""An object's cloud as a set of voxels: one sorted array of integer keys.

PIGEON stores every fused cloud voxel-quantised (``_voxel_downsample``:
``(points / voxel_size).astype(int)``, unique rows, times the voxel size) and
decides that two clouds are the same object by counting the voxels they
share (``_intersection_volume``). Both are set operations, so a cloud is kept
here as the sorted, unique ``int64`` keys of its voxels: three signed 21-bit
indices packed into one integer. Union and intersection are then
``np.union1d`` / ``np.intersect1d`` on sorted arrays, and no float ever has
to compare equal.

The quantisation truncates toward zero, as the upstream ``astype(int)`` does,
so the voxel that straddles a zero coordinate is twice as wide as the others
there too. A voxel is named by its truncated corner, not its centre.

numpy only; Python 3.8 syntax.
"""
from __future__ import annotations

import numpy as np

#: Bits per axis. 21 signed bits at 5 cm reach 52 km from the origin.
_BITS = 21
_OFFSET = 1 << (_BITS - 1)
_MASK = (1 << _BITS) - 1

EMPTY = np.zeros(0, dtype=np.int64)


def voxel_keys(points, size_m: float) -> np.ndarray:
    """The sorted, unique voxel keys of ``points``.

    Args:
        points: ``(N, 3)`` finite coordinates, metres.
        size_m: Voxel edge, metres.

    Returns:
        ``(M,)`` int64, sorted, without repeats; empty for no points.

    Raises:
        ValueError: A point too far from the origin to index, or not finite.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(pts):
        return EMPTY
    if not np.isfinite(pts).all():
        raise ValueError("voxel_keys needs finite points")
    index = np.trunc(pts / float(size_m)).astype(np.int64)
    if int(np.abs(index).max()) >= _OFFSET:
        raise ValueError("a point lies beyond the voxel index range (%d voxels of %g m)" % (_OFFSET, size_m))
    index += _OFFSET
    return np.unique((index[:, 0] << (2 * _BITS)) | (index[:, 1] << _BITS) | index[:, 2])


def voxel_points(keys, size_m: float) -> np.ndarray:
    """The ``(M, 3)`` coordinates the keys stand for: each voxel's truncated corner, metres."""
    keys = np.asarray(keys, dtype=np.int64)
    index = np.stack(((keys >> (2 * _BITS)) & _MASK, (keys >> _BITS) & _MASK, keys & _MASK), axis=1) - _OFFSET
    return index.astype(np.float64) * float(size_m)


def shared_voxels(a, b) -> int:
    """How many voxels two key sets have in common."""
    if not len(a) or not len(b):
        return 0
    return int(np.intersect1d(a, b, assume_unique=True).size)


def merged(a, b) -> np.ndarray:
    """The union of two key sets, sorted and unique."""
    if not len(a):
        return np.asarray(b, dtype=np.int64)
    if not len(b):
        return np.asarray(a, dtype=np.int64)
    return np.union1d(a, b)


def random_subset(points: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    """At most ``limit`` rows of ``points``, drawn without replacement; all of them when there are no more."""
    if len(points) <= int(limit):
        return points
    return points[rng.choice(len(points), int(limit), replace=False)]
