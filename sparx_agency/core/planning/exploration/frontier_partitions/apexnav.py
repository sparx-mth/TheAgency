"""Independent numerical implementation of the ApexNav 2-D partition (Table I protocol).

Source of the rule and constants: Robotics-STAR-Lab/ApexNav@049971b,
FrontierMap2D::{expandFrontier,splitHorizontally} and exploration_manager/launch/algorithm.xml.
Only membership is ported; inputs here are the host's free-side frontier cells.
"""
import numpy as np

from .components import components


def pca_parts(frontier, resolution):
    """Split each 8-component of >2 cells until all members are within 0.65 m of their mean."""
    for rows, cols in components(frontier, minimum=3):
        yield from _split(rows, cols, resolution)


def _split(rows, cols, resolution):
    xy = np.column_stack((cols, rows))
    offsets = (xy - xy.mean(axis=0)) * resolution
    if np.linalg.norm(offsets, axis=1).max() <= 0.65:
        yield rows, cols
        return

    covariance = offsets.T @ offsets / len(rows)
    _, axes = np.linalg.eigh(covariance)
    axis = axes[:, -1]
    # Eigen and LAPACK may return opposite signs. This matters for members
    # on the cut, which ApexNav sends to the nonnegative half. Match the
    # 2-D Eigen convention; diagonal covariance already has coordinate axes.
    if covariance[0, 1] != 0:
        pivot = axis[0] if covariance[0, 0] >= covariance[1, 1] else -axis[1]
        if pivot < 0:
            axis = -axis
    positive = offsets @ axis >= 0
    # The minimum-size test is on the original component, not on the children.
    yield from _split(rows[positive], cols[positive], resolution)
    yield from _split(rows[~positive], cols[~positive], resolution)
