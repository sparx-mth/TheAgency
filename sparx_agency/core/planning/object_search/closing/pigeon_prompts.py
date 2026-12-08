"""PIGEON's prompts for object verification, and the answers read back from them.

The wording is the released code's (``pechpo/pigeon`` at ``4640ab7``):

* **Detection confirmation** -- ``_DEFAULT_TEXT_PROMPT["Detection Confirmation"]``
  in ``pigeon/mapping/fusion_pointcloud_map.py`` (the paper's "Object PoI
  Confirmation", Appendix E.1), shown with one frame, or with a mosaic of
  several and the multi-view rule of ``multiview_confirm`` appended.
* **Candidate object generation** -- ``candidate_prompt_template`` in
  ``pigeon/planner/random_fusion_planner.py``: which classes a detector
  mistakes the target for. Its answer fills the "do not confuse with" list
  of the confirmation prompt. (It also proposes a confidence threshold,
  which upstream records and does not apply; so it is here.)
* **Final check** and **stagnation ban** -- the two questions of
  ``pigeon/planner/vlm_fusion_bev_planner.py``: whether the outlined region
  the agent is about to STOP at is the target, and whether a goal the agent
  stagnates near should be banned. Both are shown several separate images.

**Two things differ from upstream, both forced by the transport.** This
repository's model client asks the server for JSON and parses the reply
(``core/mapping/topology/llm_client.py``), so the answer format the prompts
ask for is a JSON object with the same two fields instead of ``<thought>``
and ``<answer>`` tags (:data:`PAPER_FORMAT` keeps the original lines for the
record). And the client sends one system and one user message, so the two
worked exchanges of the candidate prompt -- separate chat turns upstream --
are written into the system message.

numpy for the mosaic; otherwise standard library. Python 3.8 syntax.
"""
from __future__ import annotations

import json
import re
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

#: What every verifier request asks of the server besides the prompt.
SYSTEM = "Reply with one JSON object and nothing else."

CONFIRMATION = (
    "You are an image recognition assistant. You will be presented with an object's image captured from single or "
    "multiple views. Your task is to check whether the {goal_object} is present in the given image. Please do not "
    "confuse {goal_object} with the following objects: {object_list}. Only respond \"True\" if you are certain the "
    "{goal_object} is clearly present in the image and located indoors. Respond \"False\" if the target object is "
    "clearly not present. Respond \"Unconfirmed\" if you are unsure whether the target object is present, or if its "
    "location cannot be confidently determined. Respond \"Outdoor\" if it is present but located outdoors.")
#: The answer format upstream asks for; replaced by :data:`JSON_FORMAT` here (see the module docstring).
PAPER_FORMAT = (
    "Please follow the format like this, without bracket --\n"
    "<thought> [put your step-by-step thinking process here] </thought>\n"
    "<answer> [put True, False, Unconfirmed or Outdoor here] </answer>")
JSON_FORMAT = (
    "Please follow the format like this -- one JSON object:\n"
    "{\"thought\": \"[put your step-by-step thinking process here]\", "
    "\"answer\": \"[put True, False, Unconfirmed or Outdoor here]\"}")
MULTIVIEW_RULE = (
    "Important multi-view rule: the input is a mosaic made from multiple separate views. "
    "Evaluate every view independently. Respond True only if the same target object is clearly visible "
    "in every view. Respond False if the target object is clearly absent from one or more views. "
    "Respond Unconfirmed if any view is ambiguous, occluded, or does not provide enough evidence.")

CANDIDATE_INSTRUCTIONS = (
    "You are an intelligent agent that helps the object detector identify detected objects. \n"
    "Based on the labels I provide, you'll give the labels that may cause misdetection, potential room objects, and "
    "the confidence threshold.\n"
    "At each step, I will give you a label. You should considerthe following:\n"
    "(1) For misdetection, provide objects that may be misdetected by detectors such as YOLOv7, considering "
    "similarities in shape, color, size, etc. The labels should be in COCO classes, with at least 3 and at most 5 "
    "labels.\n"
    "(2) For the confidence score, the confidence score should be in [0.25, 0.65], as the smallest is an apple in a "
    "home (0.25) and the largest is a bed in a home (0.65).")
CANDIDATE_FORMAT = (
    "Please follow the format like this -- one JSON object:\n"
    "{\"thought\": \"[put your step-by-step thinking process here]\", "
    "\"answer\": [put a list of objects and a confidence score here]}")
#: Upstream's two worked exchanges: ``(label, thought, answer)``.
CANDIDATE_EXAMPLES = (
    ("cake",
     "In the COCO classes, confidence threshold for cake: A cake is typically round or square and can have decorative "
     "icing or layers. It is quiet smaller than a bed (0.65), but bigger than an apple (0.25), so the confidence "
     "threshold should be low, around 0.30, which is in [0.25, 0.65].\n"
     "Misdetection possibilities:\n"
     "donut: A donut, especially a large one or a stack of donuts, can resemble a cake because of its circular shape "
     "and icing-like decorations.\n"
     "pizza: A whole pizza, particularly one with thick crust or layered toppings, might resemble a cake in certain "
     "contexts.\n"
     "sandwich: A stacked sandwich, especially one with visible layers, could look similar to a layered cake.\n"
     "pie: A pie can be misdetected as a cake due to its circular shape and pastry-like crust, which is similar to a "
     "cake's appearance.",
     ["donut", "pizza", "sandwich", "pie", 0.30]),
    ("cabinet",
     "In the COCO classes, confidence threshold for cabinet: A cabinet is typically rectangular, with flat surfaces, "
     "often in the form of a box or with shelves inside. It's smaller than larger furniture pieces like beds or dining "
     "tables (0.60) but still sizable compared to smaller household objects. The confidence threshold for a cabinet "
     "should be around 0.50, which is in [0.25, 0.65].\n"
     "Misdetection possibilities:\n"
     "bookshelf: A bookshelf can be similar in shape and size to a cabinet, with a flat surface and storage space, "
     "which may lead to confusion.\n"
     "dresser: A dresser, especially one with drawers, could resemble a cabinet because of the similar rectangular "
     "shape and flat surfaces.\n"
     "closet: A closet, particularly a small one, can resemble a cabinet in terms of its rectangular form and purpose "
     "for storage.",
     ["bookshelf", "dresser", "closet", 0.50]),
)
#: The dataset's own word for a class upstream renames; it is not a "confusable" label (``_parse_category_response``).
_DENORMALISED = {"couch": "sofa", "potted plant": "plant", "tv": "tv_monitor"}
_LABEL = re.compile(r"[A-Za-z][A-Za-z0-9 _'&()/.-]{0,79}")
#: The bounds upstream gives the language model for its proposed threshold.
THRESHOLD_RANGE = (0.25, 0.65)


def confirmation_request(goal: str, confusers: Sequence[str], multiview: bool = False) -> Tuple[str, str]:
    """``(system, user)`` of one confirmation call; ``multiview`` when the image is a mosaic of views."""
    user = CONFIRMATION.format(goal_object=goal, object_list="|".join(confusers)) + "\n" + JSON_FORMAT
    if multiview:
        user += "\n\n" + MULTIVIEW_RULE
    return SYSTEM, user


def parse_confirmation(reply: Any) -> Optional[str]:
    """The answer word of a confirmation reply, lower case, or None when the reply holds none.

    Any word is returned -- the object memory reads the four it knows and
    treats another as "unconfirmed", as upstream does.
    """
    answer = reply.get("answer") if isinstance(reply, dict) else None
    if isinstance(answer, bool):
        return "true" if answer else "false"
    if not isinstance(answer, str) or not answer.strip():
        return None
    return answer.strip().strip("[]\"' ").lower() or None


def candidate_request(goal: str) -> Tuple[str, str]:
    """``(system, user)`` of the candidate-generation call for one target name."""
    examples = "\n\n".join("Label: %s\nReply: %s" % (label, json.dumps({"thought": thought, "answer": answer}))
                           for label, thought, answer in CANDIDATE_EXAMPLES)
    return CANDIDATE_INSTRUCTIONS + "\n" + CANDIDATE_FORMAT + "\n" + SYSTEM + "\n\n" + examples, goal


def parse_candidates(reply: Any, class_name: str) -> Tuple[Tuple[str, ...], float]:
    """The confusable labels and the proposed threshold of a candidate reply.

    Args:
        reply: The parsed JSON reply.
        class_name: The detector class of the target; its dataset spelling is dropped from the labels.

    Returns:
        ``(labels, threshold)``: one to five distinct labels, and a threshold in :data:`THRESHOLD_RANGE`.

    Raises:
        ValueError: The reply is not a list of one to five labels ending in such a number (upstream's own checks).
    """
    answer = reply.get("answer") if isinstance(reply, dict) else None
    if isinstance(answer, str):
        tokens: List[Any] = [part.strip().strip("\"'") for part in answer.strip().strip("[]").split(",")]
    elif isinstance(answer, (list, tuple)):
        tokens = list(answer)
    else:
        raise ValueError("candidate reply holds no answer list: %r" % (reply,))
    if not 2 <= len(tokens) <= 6:
        raise ValueError("candidate answer must hold one to five labels and a confidence score, got %r" % (tokens,))
    try:
        threshold = float(tokens[-1])
    except (TypeError, ValueError):
        raise ValueError("candidate answer must end with a numeric confidence score, got %r" % (tokens[-1],))
    if isinstance(tokens[-1], bool) or not THRESHOLD_RANGE[0] <= threshold <= THRESHOLD_RANGE[1]:
        raise ValueError("candidate confidence score must be in [%g, %g], got %r" % (THRESHOLD_RANGE + (tokens[-1],)))
    labels = [str(token).strip() for token in tokens[:-1]]
    if any(not _LABEL.fullmatch(label) for label in labels):
        raise ValueError("candidate answer holds an invalid object label: %r" % (labels,))
    own = _DENORMALISED.get(class_name, "")
    return tuple(dict.fromkeys(label for label in labels if label != own)), threshold


def is_verifier_reply(reply: Any) -> bool:
    """Whether a parsed reply is one of this module's (it holds an ``answer``), for a store that validates answers."""
    return isinstance(reply, dict) and "answer" in reply


def validate_verdict(reply: Any, kind: str) -> None:
    """Refuse a malformed verdict before it enters the answer journal."""
    if kind == "stagnation_ban":
        value = reply.get("answer") if isinstance(reply, dict) else None
        valid = value is not None and str(value).strip().lower().strip("[]\"' ").startswith(("0", "1", "t", "f", "y", "n"))
    else:
        valid = (parse_final_check(reply) if kind == "final_check" else parse_confirmation(reply)) is not None
    if not valid:
        raise ValueError("Invalid PIGEON %s answer" % kind)


#: The check before a STOP (``planner/vlm_fusion_bev_planner.py`` lines 241-251); ``{views}`` is the number of images.
FINAL_CHECK = (
    "The green outlines show the projected point-cloud boundary of a candidate 3D region in {views} view(s).\n"
    "Determine whether this region belongs to the indoor target object: {goal_object}.\n"
    "Judge the outlined region itself across the views. Do not decide based on whether the target appears "
    "elsewhere. Perspective or occlusion may make one view ambiguous.\n"
    "Respond True when the combined evidence clearly supports that the outlined region is the target object. "
    "Respond False when the combined evidence clearly shows a different object. Respond Unconfirmed when evidence "
    "is insufficient.")
FINAL_CHECK_PAPER_FORMAT = (
    "Please follow the format exactly, without brackets:\n"
    "<thought> [brief reasoning] </thought>\n"
    "<answer> [True, False, or Unconfirmed] </answer>")
FINAL_CHECK_JSON_FORMAT = (
    "Please follow the format exactly -- one JSON object:\n"
    "{\"thought\": \"[brief reasoning]\", \"answer\": \"[True, False, or Unconfirmed]\"}")
#: The answers the final check reads; anything else is an answer it could not read.
FINAL_CHECK_ANSWERS = ("true", "false", "unconfirmed")

#: The stagnation question (same file, lines 19-35). Image 1 and 2 are the maps, the rest first-person views.
STAGNATION_BAN = (
    "You are helping an indoor robot decide whether to temporarily ban its current navigation goal.\n"
    "Image 1 is the current BEV map.\n"
    "Image 2 is the current color BEV map.\n"
    "Images 3 to 6 are recent first-person views related to the current goal.\n"
    "The robot has been stagnant near this goal.\n"
    "The semantic search target is {goal_object}.\n"
    "When visible, the same current goal is marked in the first-person views by a red circular marker labeled 1.\n"
    "Reply 1 if this goal region should be banned, otherwise reply 0.\n"
    "The goal is a red point on the BEV and colored BEV map.\n"
    "Large green circle near the red point indicates that the robot fails to approach the goal point.\n"
    "If the red-point goal seems irrelevant to the semantic target or clearly unreachable, ban the goal.")
STAGNATION_BAN_PAPER_FORMAT = (
    "Please follow the format:\n"
    "<thought> [reasoning content] </thought>\n"
    "<answer> [1 or 0] </answer>")
STAGNATION_BAN_JSON_FORMAT = (
    "Please follow the format -- one JSON object:\n"
    "{\"thought\": \"[reasoning content]\", \"answer\": \"[1 or 0]\"}")


def final_check_request(goal: str, views: int) -> Tuple[str, str]:
    """``(system, user)`` of the check before a STOP, for ``views`` outlined images."""
    return SYSTEM, FINAL_CHECK.format(views=int(views), goal_object=goal) + "\n" + FINAL_CHECK_JSON_FORMAT


def parse_final_check(reply: Any) -> Optional[str]:
    """``true``, ``false`` or ``unconfirmed``; None for any other reply (upstream's ``invalid_response``)."""
    answer = parse_confirmation(reply)
    return answer if answer in FINAL_CHECK_ANSWERS else None


def stagnation_ban_request(goal: str) -> Tuple[str, str]:
    """``(system, user)`` of the stagnation question."""
    return SYSTEM, STAGNATION_BAN.format(goal_object=goal) + "\n" + STAGNATION_BAN_JSON_FORMAT


def parse_stagnation_ban(reply: Any) -> bool:
    """Whether the reply bans the goal: an answer beginning with ``1``, ``t`` or ``y``, as upstream reads it."""
    answer = reply.get("answer") if isinstance(reply, dict) else None
    if isinstance(answer, bool):
        return answer
    return str(answer).strip().strip("[]\"' ").lower().startswith(("1", "t", "y")) if answer is not None else False


def mosaic(images: Sequence[np.ndarray], rows: int = 2) -> np.ndarray:
    """Views tiled into one image, ``rows`` to a column, a short last column padded with black (``concat_images``)."""
    if not len(images):
        raise ValueError("a mosaic needs at least one view")
    if any(image.shape != images[0].shape for image in images):
        raise ValueError("the views of a mosaic must share one shape")
    columns = []
    for start in range(0, len(images), int(rows)):
        tiles = list(images[start:start + int(rows)])
        tiles += [np.zeros_like(images[0])] * (int(rows) - len(tiles))
        columns.append(np.concatenate(tiles, axis=0))
    return np.concatenate(columns, axis=1)

