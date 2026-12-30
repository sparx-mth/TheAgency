"""The object verifier: PIGEON's questions, asked of the run's own vision-language model.

The closing asks the model whether a suspected object is the target
(:meth:`ObjectVerifier.confirm`), once per episode and only when a
confirmation is first needed which classes the target is mistaken for
(:meth:`ObjectVerifier.confusing_labels`), before a STOP whether the region
it walked to is the target (:meth:`ObjectVerifier.final_check`), and when it
stagnates near a goal whether to ban it (:meth:`ObjectVerifier.should_ban`).
Prompts and parsing are ``pigeon_prompts``; this module owns the calls,
their failures and their count.

**A failed call is not an answer.** A timeout, a refused request or a reply
that is not the JSON asked for returns None, is counted, and is recorded
with its reason; the object memory then treats the object exactly as
upstream treats an unparseable reply. Identity drift of the model
(:class:`~sparx_agency.core.planning.objnav.errors.ObjNavInternalError`) is
not a failed call: it ends the run, as it does for the frontier scorer.

**The model is the run's, not the paper's.** PIGEON-ZeroShot reports its
numbers with GPT-4o; this verifier uses whatever ``RPTSearchPolicy`` was
given for frontier scoring, through the same client.

numpy; Python 3.8 syntax.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from sparx_agency.core.planning.object_search.closing.pigeon_prompts import (
    candidate_request, confirmation_request, final_check_request, mosaic, parse_candidates, parse_confirmation,
    parse_final_check, parse_stagnation_ban, stagnation_ban_request, validate_verdict)
from sparx_agency.core.planning.object_search.closing.pigeon_settings import PigeonClosingSettings
from sparx_agency.core.planning.object_search.frame_log.codec import FrameCodec
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError

#: What a model service may raise for one request that the episode outlives.
_CALL_FAILURES = (OSError, ValueError, RuntimeError, KeyError, TypeError)
#: The image format requests are sent in: the frontier scorer's (``frontier_views/scoring.WIRE_CODEC``).
WIRE_CODEC = FrameCodec(jpeg_quality=85)


class ObjectVerifier:
    """Confirmation calls for one episode's target.

    Args:
        client: The policy's vision-language client (``chat_json`` with an
            ``image_jpeg`` and a ``max_tokens`` keyword).
        goal: The target's name as the prompts say it.
        class_name: The detector class of the target.
        settings: The closing's settings.
    """

    def __init__(self, client: Any, goal: str, class_name: str, settings: PigeonClosingSettings) -> None:
        self.client, self.goal, self.class_name, self.settings = client, str(goal), str(class_name), settings
        self.calls = self.failures = self.candidate_calls = 0
        self.answers: Counter = Counter()
        self.final_checks: Counter = Counter()
        self.ban_answers: Counter = Counter()
        self.last: Dict[str, Any] = {}
        self._confusers: Optional[Tuple[str, ...]] = None
        self.candidates: Dict[str, Any] = {"status": "not asked"}

    def confusing_labels(self) -> Tuple[str, ...]:
        """Cache a valid list; never benchmark with an accidentally weakened prompt."""
        if self._confusers is not None:
            return self._confusers
        if not self.settings.confusers:
            self.candidates = {"status": "off"}
            self._confusers = ()
            return ()
        system, user = candidate_request(self.goal)
        error = None
        for attempt in range(1, self.settings.candidate_attempts + 1):
            self.candidate_calls += 1
            try:
                reply = self.client.chat_json(system, user, max_tokens=self.settings.verifier_reply_tokens,
                                              validate_answer=lambda result: parse_candidates(result, self.class_name))
                labels, threshold = parse_candidates(reply, self.class_name)
            except ObjNavInternalError:
                raise
            except _CALL_FAILURES as exc:
                error = "%s: %s" % (type(exc).__name__, exc)
                # Upstream tells the model what was wrong with its last answer before asking again.
                user = "%s\nThe previous response was invalid: %s. Please follow the requested format." % (self.goal, exc)
                continue
            # Upstream prepends its detector class, deduplicates, then drops
            # element zero when formatting the confuser list. Wire names here
            # may normalize the dataset's underscores to spaces.
            self._confusers = tuple(label for label in labels if label.replace("_", " ") != self.class_name)
            self.candidates = {"status": "answered", "attempts": attempt, "labels": list(self._confusers),
                               "recommended_reliable_threshold": threshold,
                               "applied": "the labels only; upstream records the threshold and does not apply it"}
            return self._confusers
        self.candidates = {"status": "failed", "attempts": self.settings.candidate_attempts, "error": error}
        raise ObjNavInternalError("PIGEON candidate setup failed after %d attempts: %s"
                                  % (self.settings.candidate_attempts, error))

    def confirm(self, images: Sequence[np.ndarray], multiview: bool) -> Optional[str]:
        """Ask whether the target is in ``images``.

        Args:
            images: One frame, or the frames taken of one object from several viewpoints.
            multiview: The frames are separate views of one object, shown as a mosaic under the multi-view rule.

        Returns:
            The model's answer word in lower case, or None when the call failed.
        """
        if not len(images):
            return None
        system, user = confirmation_request(self.goal, self.confusing_labels(), multiview)
        picture = mosaic(images) if multiview else images[0]
        self.calls += 1
        self.last = {"multiview": bool(multiview), "views": len(images), "image_shape": list(picture.shape[:2])}
        try:
            reply = self.client.chat_json(system, user, image_jpeg=WIRE_CODEC.encode(np.ascontiguousarray(picture)),
                                          max_tokens=self.settings.verifier_reply_tokens,
                                          validate_answer=lambda result: validate_verdict(result, "confirmation"))
        except ObjNavInternalError:
            raise
        except _CALL_FAILURES as exc:
            self.failures += 1
            self.last["failed"] = "%s: %s" % (type(exc).__name__, exc)
            return None
        answer = parse_confirmation(reply)
        if answer is None:
            self.failures += 1
            self.last["failed"] = "no answer in the reply"
            return None
        self.answers[answer] += 1
        self.last.update(answer=answer, thought=str(reply.get("thought", ""))[:400])
        return answer

    def _ask_views(self, kind: str, system: str, user: str, images: Sequence[np.ndarray]) -> Optional[Dict[str, Any]]:
        """One request showing ``images`` as separate pictures; the parsed reply, or None when the call failed."""
        self.calls += 1
        self.last = {"kind": kind, "views": len(images), "image_shape": list(images[0].shape[:2])}
        try:
            reply = self.client.chat_json(
                system, user, images_jpeg=[WIRE_CODEC.encode(np.ascontiguousarray(image)) for image in images],
                max_tokens=self.settings.verifier_reply_tokens, validate_answer=lambda result: validate_verdict(result, kind))
        except ObjNavInternalError:
            raise
        except _CALL_FAILURES as exc:
            self.failures += 1
            self.last["failed"] = "%s: %s" % (type(exc).__name__, exc)
            return None
        if isinstance(reply, dict):
            self.last["thought"] = str(reply.get("thought", ""))[:400]
        return reply

    def final_check(self, images: Sequence[np.ndarray]) -> Optional[str]:
        """Ask whether the region outlined in ``images`` is the target, before a STOP.

        Returns:
            ``true``, ``false`` or ``unconfirmed``; None when the call failed or the answer was none of them.
        """
        if not len(images):
            return None
        system, user = final_check_request(self.goal, len(images))
        reply = self._ask_views("final_check", system, user, images)
        answer = None if reply is None else parse_final_check(reply)
        if reply is not None and answer is None:
            self.failures += 1
            self.last["failed"] = "no readable answer in the reply"
        self.final_checks[answer or "invalid"] += 1
        self.last["answer"] = answer
        return answer

    def should_ban(self, images: Sequence[np.ndarray]) -> bool:
        """Ask whether the goal the agent stagnates near should be banned; a failed call says no, as upstream.

        Args:
            images: The map, the colour map, then the first-person views with the goal marked.
        """
        if not len(images):
            return False
        system, user = stagnation_ban_request(self.goal)
        reply = self._ask_views("stagnation_ban", system, user, images)
        ban = reply is not None and parse_stagnation_ban(reply)
        self.ban_answers["ban" if ban else "keep"] += 1
        self.last["answer"] = bool(ban)
        return bool(ban)

    def diagnostics(self) -> Dict[str, Any]:
        return {"calls": self.calls, "failures": self.failures, "answers": dict(self.answers),
                "final_checks": dict(self.final_checks), "stagnation_bans": dict(self.ban_answers),
                "candidate_calls": self.candidate_calls, "candidates": dict(self.candidates),
                "goal": self.goal, "last": dict(self.last)}


def probe(client: Any, settings: PigeonClosingSettings, frame_shape: Tuple[int, int] = (480, 640)) -> int:
    """Prove the model's server takes the verifier's largest request, before an episode depends on it.

    The final check shows up to ``final_check.max_views`` camera frames in
    one request and the stagnation question two maps and
    ``stagnation_ban.max_goal_views`` frames. A server whose context window
    was sized for the frontier scorer's single image refuses such a request
    (four 640x480 frames are about 4300 tokens for qwen2.5vl, against a
    4096-token window), and every final check of the run would then fail
    one by one, each read as "no readable answer" -- the STOP rule quietly
    reduced to its cooldown. This asks once, up front, with blank frames.

    Args:
        client: The vision-language client the verifier will use.
        settings: The closing's settings.
        frame_shape: ``(height, width)`` of a camera frame.

    Returns:
        The number of images sent; 0 when neither rule is on and nothing was asked.

    Raises:
        RuntimeError: The request failed; the message carries the server's own reason.
    """
    count = max(settings.final_check.max_views if settings.final_check.enabled else 0,
                2 + settings.stagnation_ban.max_goal_views if settings.stagnation_ban.enabled else 0)
    if not count:
        return 0
    verifier = ObjectVerifier(client, "target", "target", settings)
    verifier.should_ban([np.zeros(tuple(frame_shape) + (3,), dtype=np.uint8)] * count)
    if verifier.failures:
        raise RuntimeError(
            "the vision-language model did not take the PIGEON verifier's largest request (%d images of %dx%d in one "
            "message): %s. Give its server a context window that holds them (LLM_NUM_CTX; 8192 holds six 640x480 "
            "frames for qwen2.5vl), or lower final_check.max_views / stagnation_ban.max_goal_views"
            % (count, frame_shape[1], frame_shape[0], verifier.last.get("failed")))
    return count

