"""The lengths the locally designed partitions share, each in metres and each with the reason for its value.

Lengths, not counts of cells: a rule stated in metres reads the same on a
grid of another resolution, and each number can be checked against the
robot and the camera it was taken from. They are fixed here, not exposed as
settings, for the reason the published rules' are: a partition's name is
then one definition, and two runs under one name asked the same questions.
A different value is a different partition and gets its own name -- which
is what ``opening_view`` and ``opening_visit`` are to each other.
"""

#: Two boundary cells nearer than this, with nothing known between them, are one opening: twice the planner's
#: preferred standoff (``RPTSettings.planner_params().inflate_radius_m``, 0.30), the narrowest gap a route is
#: planned through by choice. A body does not pass between them, so they are not two places.
JOIN_M = 0.6

#: What one picture frames: the width the benchmark camera (79 degrees across, a twentieth of the width off
#: each border -- ``ViewSettings.border_fraction``) holds from two metres, 2.9 m. A cluster no wider has every
#: cell within a metre and a half of its centre.
VIEW_M = 3.0

#: What one visit maps: the benchmark depth camera's range (``CameraSpec.max_depth_m``, 5 m on HM3D and MP3D
#: alike). A cluster no wider has every cell within half that range of its centre, and a boundary that far
#: across unknown from another is mapped away by a visit to it.
VISIT_M = 5.0

#: The shortest group worth a question: half a metre of boundary, which is ``NodeSettings.min_cells`` at the
#: method's 0.1 m -- a gap a body cannot pass is no way anywhere.
FLOOR_M = 0.5

#: The radius a cell's facing is averaged over, so a staircase along a diagonal reads as the diagonal.
SMOOTH_M = 0.3


def cells(metres, resolution):
    """``metres`` as a whole number of cells on a grid of ``resolution`` metres a cell, never under one."""
    return max(1, int(round(float(metres) / float(resolution))))

