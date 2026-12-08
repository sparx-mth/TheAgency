"""MP3D goal names from ASCENT's pinned VLFM (584ed560, habitat_policies.py:29).

Keys are dataset categories, values are inference names, not extra labels for
the existing policy presets. Only the table row has mixed COCO/open aliases.
"""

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


def target_floor(category):
    """Least possible target score after branch selection (mixed aliases can fall back)."""
    return COCO_SCORE if all(name in COCO for name in GOALS[category].split("|")) else OPEN_SCORE
