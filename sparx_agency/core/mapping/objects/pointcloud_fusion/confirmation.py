"""What a verifier's answer does to a fused object.

PIGEON asks a vision-language model whether a suspected object really is the
target, and applies the answer with ``_update_confidence_by_response``
(``fusion_pointcloud_map.py`` lines 1163-1238):

``true``
    The object is confirmed and its confidence is multiplied by 1.2, capped
    at 1.
``false``
    Not confirmed; confidence multiplied by 0.7.
``unconfirmed``
    Not confirmed; confidence unchanged.
``outdoor``
    Confirmed as the class but out of reach: the confidence is negated and
    the object blacklisted, so it is never suspected or walked to again.

Any other answer -- a verifier that failed or wrote something else -- is read
as ``unconfirmed``: upstream assigns ``confirmed = response in ["true",
"outdoor"]`` for whatever it received. Every applied answer counts toward
the object's confirmation budget and stamps the step.

Standard library only; Python 3.8 syntax.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from sparx_agency.core.mapping.objects.pointcloud_fusion.settings import FusionSettings
from sparx_agency.core.mapping.objects.pointcloud_fusion.tracks import FusedObject

TRUE, FALSE, UNCONFIRMED, OUTDOOR = "true", "false", "unconfirmed", "outdoor"
#: The answers a verifier may give, lower case.
RESPONSES = (TRUE, FALSE, UNCONFIRMED, OUTDOOR)


def normalise_response(response: Optional[str]) -> str:
    """``response`` as one of :data:`RESPONSES`; anything else, None included, is ``unconfirmed``."""
    word = str(response).strip().lower() if response is not None else ""
    return word if word in RESPONSES else UNCONFIRMED


def apply_response(obj: FusedObject, label: str, response: Optional[str], step: int,
                   settings: FusionSettings, context: str = "single_view") -> Optional[Dict[str, Any]]:
    """Apply one verifier answer to ``obj``'s evidence for ``label``.

    Args:
        obj: The object the answer is about.
        label: The target label.
        response: The answer; normalised by :func:`normalise_response`.
        step: The memory's step, stamped on the object.
        settings: The memory's constants (the two confidence factors).
        context: ``single_view`` or ``multiview``, for the record.

    Returns:
        A record of the change, or None when the object has no cloud for
        ``label`` (nothing is applied or counted then).
    """
    track = obj.labels.get(label)
    if track is None or track.is_empty:
        return None
    answer = normalise_response(response)
    before = {"confidence": float(track.confidence), "confirmed": bool(obj.confirmed)}
    obj.last_confirm_step = int(step)
    obj.confirmation_count += 1
    obj.confirmed = answer in (TRUE, OUTDOOR)
    if answer == TRUE:
        obj.true_confirmation_count += 1
        track.confidence = min(1.0, track.confidence * settings.confirm_boost)
    elif answer == FALSE:
        track.confidence *= settings.confirm_decay
    elif answer == OUTDOOR and track.confidence > 0:
        track.confidence *= -1.0
        obj.blacklisted = True
    return {"step": int(step), "context": str(context), "object_id": int(obj.id), "response": answer,
            "before": before, "after": {"confidence": float(track.confidence), "confirmed": bool(obj.confirmed),
                                        "confirmation_count": int(obj.confirmation_count),
                                        "blacklisted": bool(obj.blacklisted)}}
