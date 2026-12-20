"""MP3D goal names from ASCENT's pinned VLFM (584ed560, habitat_policies.py:29).

Keys are dataset categories, values are inference names, not extra labels for
the existing policy presets. Only the table row has mixed COCO/open aliases.
"""
from dataclasses import dataclass
from typing import Tuple

GOALS = {
    "chair": "chair", "table": "table|dining table|coffee table|side table|desk",
    "picture": "framed photograph", "cabinet": "cabinet", "cushion": "pillow",
    "sofa": "couch", "bed": "bed", "chest_of_drawers": "nightstand",
    "plant": "potted plant", "sink": "sink", "toilet": "toilet", "stool": "stool",
    "towel": "towel", "tv_monitor": "tv", "shower": "shower", "bathtub": "bathtub",
    "counter": "counter", "fireplace": "fireplace", "gym_equipment": "gym equipment",
    "seating": "seating", "clothes": "clothes",
}
LABELS = tuple(label for names in GOALS.values() for label in names.split("|"))
CAPTION = " . ".join(LABELS) + " ."
COCO = ("chair", "dining table", "couch", "bed", "potted plant", "sink", "toilet", "tv")
COCO_SCORE = 0.80
OPEN_SCORE = 0.40
STAIR_SCORE = 0.60


@dataclass(frozen=True)
class AscentBox:
    """Float pixel coordinates for diagnostics; unlike Detection2D these are not servo boxes."""

    label: str
    score: float
    bbox_xyxy: Tuple[float, float, float, float]
    frame_w: int
    frame_h: int
