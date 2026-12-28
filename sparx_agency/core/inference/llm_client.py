"""Protocol-independent JSON prompting, route selection and answer replay."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from typing import Any, Dict, Optional, Sequence

from .answer_cache import request_key
from .backends.http_transport import HttpTransport
from .config import LLMConfig, Route
from .interfaces import ModelBackend


class LLMClient:
    """JSON-first chat client over Ollama or an OpenAI-compatible server.

    Call as::

        llm = LLMClient.from_env()
        reply = llm.chat_json(system="...", user="...")

    ``reply`` is whatever dict the model wrote. If the reply wasn't
    valid JSON, :meth:`chat_json` raises ``ValueError`` with the raw
    text for logging.
    """

    def __init__(
        self,
        cfg: Optional[LLMConfig] = None,
        answers=None,
        *,
        validate_answer=None,
        backend: Optional[ModelBackend] = None,
    ):
        """Args:
        cfg: The connection settings; read from the environment when None.
        answers: An :class:`~sparx_agency.core.inference.answer_cache.LLMAnswerStore`
            that answers a request it holds and records every answer used, or None.
        validate_answer: Optional JSON schema check before an answer enters the replay store.
        """
        self.cfg = cfg or LLMConfig.from_env()
        self._backend = backend
        self._transport = HttpTransport(self.cfg) if backend is None else getattr(backend, "transport", None)
        self.answers = answers
        self.validate_answer = validate_answer

    # -- Public --------------------------------------------------------
    @classmethod
    def from_env(cls) -> "LLMClient":
        """Build a client whose config is read from the environment."""
        return cls(LLMConfig.from_env())

    def chat_json(
        self,
        system: str,
        user: str,
        temperature: Optional[float] = None,
        reasoning: bool = False,
        *,
        image_jpeg: Optional[bytes] = None,
        max_tokens: Optional[int] = None,
        images_jpeg: Optional[Sequence[bytes]] = None,
        validate_answer=None,
    ) -> Dict[str, Any]:
        """Send system+user prompt, return the parsed JSON dict.

        Args:
            system: The system prompt.
            user: The user prompt.
            temperature: Sampling temperature; the config's when None.
            reasoning: Use the config's ``reasoning_model``, with its own
                timeout and reply cap, instead of the default model. For the
                one call per loop point that values every node of the search.
            max_tokens: Reply cap for this call alone; the route's own when
                None. For a caller whose answer is longer than the route's
                usual one (the object verifier reasons before it answers,
                where the frontier scorer's route is capped at a number).
            images_jpeg: Several JPEGs sent as separate images of one user
                message, in order, instead of ``image_jpeg`` (give one or the
                other). For a prompt that speaks of "image 1", "image 2":
                the object verifier's views of one region. A list of one is
                the same request as ``image_jpeg``.

        Raises:
            ValueError: The model's reply was not rescuable JSON.
            RuntimeError: The HTTP request failed after retry, or the
                server reply had an unexpected shape.
        """
        text = self.chat_text(
            system,
            user,
            temperature,
            reasoning=reasoning,
            image_jpeg=image_jpeg,
            max_tokens=max_tokens,
            images_jpeg=images_jpeg,
            validate_answer=validate_answer,
        )
        return _best_effort_json(text)

    def chat_text(
        self,
        system: str,
        user: str,
        temperature: Optional[float] = None,
        reasoning: bool = False,
        *,
        image_jpeg: Optional[bytes] = None,
        max_tokens: Optional[int] = None,
        images_jpeg: Optional[Sequence[bytes]] = None,
        validate_answer=None,
    ) -> str:
        """Send system+user prompt, return the raw reply text."""
        t = self.cfg.temperature if temperature is None else float(temperature)
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
            raise ValueError("max_tokens must be a positive integer or None, got %r" % (max_tokens,))
        frames = None
        if images_jpeg is not None:
            if image_jpeg is not None:
                raise ValueError("give image_jpeg or images_jpeg, not both")
            frames = [bytes(frame) for frame in images_jpeg]
            if not frames:
                raise ValueError("images_jpeg must hold at least one image")
            if len(frames) == 1:  # one image is the single-image request, replay key included
                image_jpeg, frames = frames[0], None
        cap = (
            (self.cfg.reasoning_max_tokens if reasoning else self.cfg.max_tokens)
            if max_tokens is None
            else max_tokens
        )
        route = Route(
            model=self.cfg.reasoning_model if reasoning else self.cfg.model,
            timeout_s=self.cfg.reasoning_timeout_s if reasoning else self.cfg.timeout_s,
            max_tokens=cap,
            num_ctx=int(self.cfg.reasoning_num_ctx) if reasoning else self.cfg.num_ctx,
        )
        backend = self.backend
        key = entry = None
        validate = self.validate_answer if validate_answer is None else validate_answer
        if self.answers is not None:
            digest = hashlib.sha256(image_jpeg).hexdigest() if image_jpeg is not None else None
            if frames is not None:  # several images: one digest over theirs, in order
                digest = hashlib.sha256(
                    "".join(hashlib.sha256(f).hexdigest() for f in frames).encode()
                ).hexdigest()
            seed, context, think = backend.cache_options(route, digest is not None)
            key = request_key(
                self.cfg.backend,
                route.model,
                system,
                user,
                t,
                seed,
                context,
                route.max_tokens,
                scope=self.answers.scope,
                image_sha256=digest,
                think=think,
            )
            entry = {
                "route": "reasoning" if reasoning else "default",
                "model": route.model,
                "system": system,
                "user": user,
            }
            if digest is not None:
                entry["image_sha256"] = digest
            if frames is not None:
                entry["images"] = len(frames)
            if think is not None:
                entry["think"] = think
            stored = self.answers.get(key)
            if stored is not None:
                if validate is not None:
                    validate(_best_effort_json(stored))
                self.answers.put(key, stored, dict(entry, source="replay"))
                return stored
        backend.last_reply = {}
        image = base64.b64encode(image_jpeg).decode("ascii") if image_jpeg is not None else None
        chat = backend.complete
        if frames is not None:
            text = chat(system, user, t, route, images=[base64.b64encode(f).decode("ascii") for f in frames])
        else:
            text = (
                chat(system, user, t, route, image=image)
                if image is not None
                else chat(system, user, t, route)
            )
        if key is not None:
            if validate is not None:
                validate(_best_effort_json(text))
            self.answers.put(key, text, dict(entry, source="model", reply=dict(self.last_reply)))
        return text

    def set_answer_scope(self, scope: Optional[str]) -> None:
        """Key the answer store's entries to ``scope`` (the episode in force) from now on; nothing without a store."""
        if self.answers is not None:
            self.answers.scope = scope

    def answer_stats(self) -> Optional[Dict[str, int]]:
        """The answer store's counters so far (replayed, repeated, asked, recorded), or None without a store."""
        return None if self.answers is None else dict(self.answers.stats)

    @property
    def backend(self) -> ModelBackend:
        if self._backend is None:
            from .factory import create_backend

            self._backend = create_backend(self._transport)
        return self._backend

    @property
    def sess(self):
        return self._transport.sess

    @sess.setter
    def sess(self, session):
        self._transport.sess = session

    @property
    def exclusive(self):
        return self.backend.exclusive

    @exclusive.setter
    def exclusive(self, value):
        self.backend.exclusive = value

    @property
    def last_reply(self):
        return self.backend.last_reply

    def ping(self) -> bool:
        return self.backend.ping()


# ---------------------------------------------------------------------
#  Reply-field coercion
# ---------------------------------------------------------------------
_TRUE_WORDS = frozenset(("true", "yes", "y", "1"))
_FALSE_WORDS = frozenset(("false", "no", "n", "0", ""))


def coerce_bool(value: Any, default: bool = False) -> bool:
    """Read a model's boolean field, which is often not a boolean.

    ``bool()`` is the wrong tool and fails in the dangerous direction:
    small instruct models routinely answer ``{"match": "false"}`` with the
    word quoted, and ``bool("false")`` is ``True`` because the string is
    non-empty. Flown consequence: qwen2.5:3b-instruct returned the string
    ``"false"`` for every non-matching class, the target watcher read every
    detection as a hit, and the hospital search latched ``/target_seen`` on
    the first object it ever saw — a shelf, carrying the model's own
    reason "CLASS is a different object".

    Numbers are safe under ``float()`` (``float("0.9")`` is 0.9), so this
    quirk is specific to booleans and this helper is the only place that
    should read one out of a reply.

    Args:
        value: The raw field from the parsed reply (bool, str, or number).
        default: Returned when the value is absent or unrecognised.

    Returns:
        The boolean the model meant.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        word = value.strip().lower()
        if word in _TRUE_WORDS:
            return True
        if word in _FALSE_WORDS:
            return False
    return default


# ---------------------------------------------------------------------
#  JSON rescue
# ---------------------------------------------------------------------
_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)


def _best_effort_json(text: str) -> Dict[str, Any]:
    """Parse a model reply that may be fenced or padded with prose.

    Small models sometimes wrap their JSON in ``` fences or prepend a
    one-line explanation. Strip the fence, pull out the first ``{...}``
    block, and try ``json.loads``.

    Raises:
        ValueError: No parseable JSON object was found; the raw text is
            included in the message for logging.
    """
    t = text.strip()
    # ``` fences
    if t.startswith("```"):
        t = t.strip("`")
        # drop an optional 'json' tag on the first line
        nl = t.find("\n")
        if nl > 0:
            t = t[nl + 1 :]
    # Try direct
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    # Pull first { ... }
    m = _JSON_OBJ.search(t)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    raise ValueError(f"LLM did not return valid JSON. Raw:\n{text}")
