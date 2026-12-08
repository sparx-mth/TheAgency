"""VLFM-family membership only, not its obstacle map, area filter or waypoints.

``contour_to_frontiers`` is verbatim (except the Numba decorator) from
naokiyokoyama/frontier_exploration@8523aa857e4b81d15e14a506fe94a77d5f2e7d5d,
frontier_exploration/frontier_detection.py:189-222. ``contour_parts`` is our adapter.
"""
# MIT License (upstream function below)
# Copyright (c) 2024 Naoki Yokoyama
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from importlib import import_module

import numpy as np


def contour_to_frontiers(contour, unexplored_mask):
    """Given a contour from OpenCV, return a list of numpy arrays. Each array contains
    contiguous points forming a single frontier. The contour is assumed to be a set of
    contiguous points, but some of these points are not on any frontier, indicated by
    having a value of 0 in the unexplored mask. This function will split the contour
    into multiple arrays that exclude such points."""
    bad_inds = []
    num_contour_points = len(contour)
    for idx in range(num_contour_points):
        x, y = contour[idx][0]
        if unexplored_mask[y, x] == 0:
            bad_inds.append(idx)
    frontiers = np.split(contour, bad_inds)
    # np.split is fast but does NOT remove the element at the split index
    filtered_frontiers = []
    front_last_split = (
        0 not in bad_inds
        and len(bad_inds) > 0
        and max(bad_inds) < num_contour_points - 2
    )
    for idx, f in enumerate(frontiers):
        # a frontier must have at least 2 points (3 with bad ind)
        if len(f) > 2 or (idx == 0 and front_last_split):
            if idx == 0:
                filtered_frontiers.append(f)
            else:
                filtered_frontiers.append(f[1:])
    # Combine the first and last frontier if the first point of the first frontier and
    # the last point of the last frontier are the first and last points of the original
    # contour. Only check if there are at least 2 frontiers.
    if len(filtered_frontiers) > 1 and front_last_split:
        last_frontier = filtered_frontiers.pop()
        filtered_frontiers[0] = np.concatenate((last_frontier, filtered_frontiers[0]))
    return filtered_frontiers


def _dense_walk(contour):
    """Expand each OpenCV SIMPLE edge (horizontal, vertical or diagonal), start excluded."""
    vertices = contour.reshape(-1, 2)
    delta = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.max(np.abs(delta), axis=1)
    ends = np.cumsum(lengths)
    step = np.arange(1, ends[-1] + 1) - np.repeat(ends - lengths, lengths)
    points = np.repeat(vertices, lengths, axis=0) + step[:, None] * np.repeat(np.sign(delta), lengths, axis=0)
    return points.reshape(-1, 1, 2)


def contour_parts(free, frontier):
    """Trace the free region, but classify its contour pixels by *our* frontier mask."""
    cv2 = import_module('cv2')
    contours, _ = cv2.findContours(free.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    claimed = np.zeros_like(frontier)
    for contour in contours:
        for segment in contour_to_frontiers(_dense_walk(contour), frontier):
            xs, ys = segment.reshape(-1, 2).T
            # A one-pixel isthmus can occur twice on a walk or on adjoining
            # contours. An inventory counts cells, not contour visits.
            flat = np.unique(np.ravel_multi_index((ys, xs), frontier.shape))
            flat = flat[~claimed.flat[flat]]
            if flat.size:
                claimed.flat[flat] = True
                yield np.unravel_index(flat, frontier.shape)
