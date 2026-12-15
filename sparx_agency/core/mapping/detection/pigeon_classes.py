"""Which detector PIGEON asks for a class, and under which name.

PIGEON (``pechpo/pigeon`` at ``4640ab7``, MIT) names its target once per
episode and routes it by name alone (``pigeon/planner/random_object_planner.py``):

* lines 136-148: a few dataset categories are renamed to COCO's words
  (``sofa`` -> ``couch``); every other category is asked for verbatim,
  underscores included (``chest_of_drawers``);
* lines 70-89: a class whose stripped, lower-cased name is one of the 80 COCO
  names goes to YOLOv7, anything else to OWLv2;
* lines 151-152: the literal class ``staircases`` joins the query while
  multi-floor stair processing is on, and is therefore always OWLv2's.

This repository's clients send normalised labels (``chest of drawers``:
``core/common/label_match.normalize_label``), so :func:`detector_class`
also restores the dataset's own spelling before upstream's table is applied.
A client may send either form and the detector is asked for upstream's.

Standard library only; Python 3.8 syntax.
"""
from __future__ import annotations

from typing import Dict, Tuple

#: The 80 COCO names in class-index order, as PIGEON's ``pigeon/models/coco_classes.py`` lists them: what a
#: YOLOv7 class index is called, and the membership test of the routing.
COCO_CLASSES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)
_COCO_SET = frozenset(COCO_CLASSES)

#: The class upstream adds to every query while multi-floor stair processing is on.
STAIRCASES = "staircases"

#: This repository's words for a staircase (``object_search/perception/target_prompts.STAIR_LABELS``). A client
#: that asks for either is asking for upstream's one stair class: sent verbatim they would be a second and
#: a third stair query competing with ``staircases`` for every box, and upstream's query list would no
#: longer be ``[target, staircases]``.
STAIR_PROMPTS: Tuple[str, ...] = ("stairs", "staircase")

#: Dataset category -> the class upstream asks its detectors for (``random_object_planner.py`` lines 136-148;
#: the first three are MP3D's and HM3D's, the rest HM3D-OVON's).
UPSTREAM_CLASS_NAMES: Dict[str, str] = {
    "sofa": "couch",
    "plant": "potted plant",
    "tv_monitor": "tv",
    "freezer": "refrigerator",
    "flower vase": "vase",
    "flowerpot": "potted plant",
    "decorative plant": "potted plant",
    "bedframe": "bed",
}

#: This repository's normalised label -> the dataset's own spelling, for the MP3D categories written with an
#: underscore (checked against ``category_to_task_category_id`` of the MP3D ObjectNav v1 validation split).
DATASET_SPELLING: Dict[str, str] = {
    "chest of drawers": "chest_of_drawers",
    "gym equipment": "gym_equipment",
    "tv monitor": "tv_monitor",
}


def detector_class(prompt: str) -> str:
    """The class upstream asks its detectors for when the target is ``prompt``.

    Args:
        prompt: A dataset category (``tv_monitor``), this repository's
            normalised form of one (``tv monitor``), or upstream's own class
            name (``tv``).

    Returns:
        Upstream's detector class: its renamed word where it has one, the
        dataset's verbatim spelling otherwise; ``staircases`` for this
        repository's stair prompts.
    """
    name = str(prompt).strip()
    if name in STAIR_PROMPTS:
        return STAIRCASES
    name = DATASET_SPELLING.get(name, name)
    return UPSTREAM_CLASS_NAMES.get(name, name)


def routes_to_yolov7(class_name: str) -> bool:
    """Upstream's routing test: exact membership of the lower-cased name in the 80 COCO names."""
    return str(class_name).strip().lower() in _COCO_SET
