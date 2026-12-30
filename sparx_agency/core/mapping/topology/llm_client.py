"""Tiny HTTP wrapper around a local LLM for the scene-graph stack.

Two backends, chosen by the ``LLM_BACKEND`` env var:

``LLM_BACKEND=ollama`` (default)
    Talks to an Ollama server at ``LLM_BASE_URL`` (default
    ``http://localhost:11434``). Model name in ``LLM_MODEL``
    (default ``qwen2.5:3b-instruct``). No API key needed.

``LLM_BACKEND=openai`` (or ``openai-compat``)
    Talks to any OpenAI-compatible ``/chat/completions`` endpoint
    (OpenAI, Together, Groq, vLLM, llama-cpp-server, LM Studio, ...).
    Needs ``LLM_BASE_URL`` (e.g. ``https://api.openai.com/v1``) and,
    if the server requires it, ``LLM_API_KEY``.

 Two models, one client. ``LLM_MODEL`` (default ``qwen2.5:3b-instruct``) serves
the cheap, frequent calls; ``LLM_REASONING_MODEL`` (default
``qwen2.5:14b-instruct``, with ``LLM_REASONING_TIMEOUT_S``,
``LLM_REASONING_MAX_TOKENS`` and ``LLM_REASONING_NUM_CTX``) serves the one
judgement per loop point that the search cannot afford to get wrong -- see
:attr:`LLMConfig.reasoning_model`. Callers select it with
``chat_json(..., reasoning=True)``.

The client keeps one ``requests.Session`` per instance, forces JSON
output when possible (Ollama ``format: json`` / OpenAI
``response_format: json_object``), and retries once with a short
backoff on network errors. Callers get a plain Python dict parsed from
the model's JSON reply.

This module is ROS-free on purpose and has zero import-time side
effects: nothing reads the environment or opens a connection until
:meth:`LLMConfig.from_env` / a chat method is called.

Note on the JSON rescue: :func:`sparx_agency.core.mapping.topology.
llm_nav_planner._extract_json_dict` is a deliberate separate sibling —
it returns ``None`` on failure and repairs trailing commas for a
callable-based planner, while :func:`_best_effort_json` here raises
``ValueError`` (carrying the raw text) per this client's contract.
Ported from the SJTU ``semantic_mapper/llm_client.py``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import requests

from sparx_agency.core.mapping.topology.llm_answer_cache import request_key

#: A prompt Ollama evaluated at fewer tokens than one per this many characters was cut. English prompts of
#: the node oracle run at 3.7-4.0 characters per token under the Qwen tokenizer; the 2026-10-28 sweep's
#: silently truncated oracle prompt read 7.8 (16,015 characters as 2,050 tokens in a 4,096 window).
TRUNCATION_CHARS_PER_TOKEN = 6.0
#: Below this many prompt characters the template's own tokens dominate and the ratio says nothing.
TRUNCATION_MIN_CHARS = 2000
DEFAULT_VISION_MODEL = "qwen2.5vl:7b"


def _seed_from_env(raw: str) -> Optional[int]:
    """``""`` or ``"none"`` means send no seed; anything else must parse."""
    text = str(raw).strip().lower()
    if text in ("", "none", "null"):
        return None
    return int(text)


# ---------------------------------------------------------------------
#  Config
# ---------------------------------------------------------------------
@dataclass
class LLMConfig:
    """Connection settings for :class:`LLMClient`.

    Attributes:
        backend: ``"ollama"``, ``"openai"`` or ``"openai-compat"``.
        base_url: Server root URL (no trailing slash).
        model: Model name understood by the backend -- the DEFAULT model, for
            the cheap, frequent calls (room-type classification, target-name
            matching).
        api_key: Bearer token for OpenAI-compatible servers ("" = none).
        temperature: Default sampling temperature. 0.0, not 0.2: an
            "optimal" visit order that changes when the scene graph did not
            is not auditable, and a search nobody can replay from a recording
            is a search nobody can debug.
        timeout_s: Per-request timeout in seconds, for the default model.
        seed: Sampling seed sent to backends that accept one. None sends no
            seed at all. With temperature 0 this is belt and braces, but
            Ollama's greedy decode is not bit-stable across keep-alive
            reloads without it.
        keep_alive: How long the backend should hold the model in memory.
            Ollama unloads after 5 minutes idle by default, and the oracle
            ticks every 10 s but can be quiet for longer -- a cold reload
            costs more than ``timeout_s`` and lands the tick in the uniform
            fallback, which reads as "the LLM said nothing useful" when in
            fact it was never asked.
        max_tokens: Cap on the reply. A small model that falls into repeating
            a JSON fragment otherwise runs until ``timeout_s``, producing the
            same silent uniform-fallback tick.
        reasoning_model: The model for the REASONING call -- the search
            oracle that values every node of the search from the whole
            state of the map. That judgement is where a small model is
            weakest, and the search makes it only at loop points, so a
            larger and slower model is affordable here. The oracle's prompt
            is a named version tuned per model
            (``search_node_prompts.py``): name the version that goes with
            the model named here. ``qwen2.5:14b-instruct`` by default: ~9 GB at
            Q4, which fits beside Habitat in the 30 GB of the development
            laptop and answers a dozen-node prompt in about a minute on its
            CPU; ``qwen2.5:32b-instruct`` (~20 GB, several minutes) where the
            RAM allows, or a hosted model through the OpenAI-compatible
            backend. A model named here must be provisioned: the runtime's
            health check looks for it and refuses to run without it, rather
            than falling back to the small model unannounced.
        reasoning_timeout_s: Timeout for that call. Generous by default: the
            search waits for its answer rather than running on a guess, and
            a 14B model on a CPU takes a minute or two per call.
        reasoning_max_tokens: Reply cap for that call. A dozen nodes with a
            reason each is ~600 tokens; models that think aloud need room.
        reasoning_num_ctx: Context window requested for that call (Ollama
            ``num_ctx``). The node prompt is ~1.5K tokens plus the reply;
            Ollama truncates a request that outgrows its window from the
            FRONT, which would silently drop the system prompt, so
            the window is asked for explicitly rather than left to the
            server's default.
        num_ctx: Context window requested for the DEFAULT route (Ollama
            ``num_ctx``). None sends none, and the server's own default
            applies -- unless the reasoning model IS the default model, in
            which case :meth:`__post_init__` sets it to
            ``reasoning_num_ctx``. Ollama keys a loaded model by its context:
            two routes to one model with two windows make every call of the
            rarer one wait for a reload that a busy runner never grants. The
            2026-10-28 GT sweep (qwen2.5:3b in both roles, labels at the
            server's 4,096, the oracle at 8,192, 20 workers) answered zero
            oracle calls in 2,000 episodes: each hung to its timeout, and
            once 512 hung in the server's queue every one was an HTTP 503.
        num_gpu: Ollama ``num_gpu`` per request: how many layers the server
            may place on the GPU. None leaves it to the server (every layer
            that fits); ``-1`` asks for all of them, ``0`` keeps inference
            on the CPU even on a server that has a card. The Gibson
            runtime's GPU placement plan (``gibson/gpu_plan.py``) sets it
            through ``LLM_NUM_GPU`` so the LLM -- the slowest process by an
            order of magnitude -- is the first to get the card.
    """

    backend: str = "ollama"
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:3b-instruct"
    api_key: str = ""
    temperature: float = 0.0
    timeout_s: float = 30.0
    seed: Optional[int] = 0
    keep_alive: str = "30m"
    max_tokens: int = 768
    reasoning_model: str = "qwen2.5:14b-instruct"
    reasoning_timeout_s: float = 600.0
    reasoning_max_tokens: int = 2048
    reasoning_num_ctx: int = 8192
    num_gpu: Optional[int] = None
    num_ctx: Optional[int] = None
    num_batch: Optional[int] = None   # Ollama prefill tokens per batch, not concurrent requests
    vision_think: Optional[bool] = None  # Ollama image requests only; None preserves the model default.

    def __post_init__(self) -> None:
        if not str(self.reasoning_model).strip():
            self.reasoning_model = self.model
        if self.num_ctx is None and self.reasoning_model == self.model:
            self.num_ctx = int(self.reasoning_num_ctx)      # one model, one window: see ``num_ctx``
        if self.num_gpu is not None and (isinstance(self.num_gpu, bool) or int(self.num_gpu) < -1):
            raise ValueError("num_gpu must be None, -1 (all layers) or a non-negative layer count")
        if self.num_batch is not None and (type(self.num_batch) is not int or self.num_batch < 1):
            raise ValueError("num_batch must be a positive integer")

    @classmethod
    def from_env(cls, *, vision: bool = False) -> "LLMConfig":
        """Build the text routes, or one bounded multimodal route for the ObjectNav frontier scorer."""

        def get(k: str, d: str) -> str:
            return os.environ.get(k, d)

        model = get("LLM_MODEL", DEFAULT_VISION_MODEL if vision else "qwen2.5:3b-instruct")
        ctx = get("LLM_NUM_CTX", "4096" if vision else "").strip()
        batch = get("LLM_NUM_BATCH", "256" if vision else "").strip()
        timeout = float(get("LLM_TIMEOUT_S", "120" if vision else "30"))
        tokens = int(get("LLM_MAX_TOKENS", "32" if vision else "768"))
        backend = get("LLM_BACKEND", "ollama").strip().lower()
        think = get("LLM_VISION_THINK", "").strip() if vision and backend == "ollama" else ""
        if think not in ("", "0", "1"):
            raise ValueError("LLM_VISION_THINK must be unset, 0 or 1")
        return cls(
            backend=backend,
            base_url=get("LLM_BASE_URL", "http://localhost:11434").rstrip("/"),
            model=model,
            api_key=get("LLM_API_KEY", ""),
            temperature=float(get("LLM_TEMPERATURE", "0")),
            timeout_s=timeout,
            seed=_seed_from_env(get("LLM_SEED", "0")),
            keep_alive=get("LLM_KEEP_ALIVE", "30m"),
            max_tokens=tokens,
            reasoning_model=model if vision else get("LLM_REASONING_MODEL", "qwen2.5:14b-instruct"),
            reasoning_timeout_s=timeout if vision else float(get("LLM_REASONING_TIMEOUT_S", "600")),
            reasoning_max_tokens=tokens if vision else int(get("LLM_REASONING_MAX_TOKENS", "2048")),
            reasoning_num_ctx=int(ctx or "4096") if vision else int(get("LLM_REASONING_NUM_CTX", "8192")),
            num_gpu=int(get("LLM_NUM_GPU", "").strip()) if get("LLM_NUM_GPU", "").strip() else None,
            num_ctx=int(ctx) if ctx else None, num_batch=int(batch) if batch else None,
            vision_think=None if not think else think == "1",
        )

    def models(self) -> Tuple[str, ...]:
        """Every model this config names, deduplicated -- what a health check must find provisioned."""
        return tuple(dict.fromkeys((self.model, self.reasoning_model)))


# ---------------------------------------------------------------------
#  Client
# ---------------------------------------------------------------------
class LLMClient:
    """JSON-first chat client over Ollama or an OpenAI-compatible server.

    Call as::

        llm = LLMClient.from_env()
        reply = llm.chat_json(system="...", user="...")

    ``reply`` is whatever dict the model wrote. If the reply wasn't
    valid JSON, :meth:`chat_json` raises ``ValueError`` with the raw
    text for logging.
    """

    def __init__(self, cfg: Optional[LLMConfig] = None, answers=None, *, validate_answer=None):
        """Args:
            cfg: The connection settings; read from the environment when None.
            answers: An :class:`~sparx_agency.core.mapping.topology.llm_answer_cache.LLMAnswerStore`
                that answers a request it holds and records every answer used, or None.
            validate_answer: Optional JSON schema check before an answer enters the replay store.
        """
        self.cfg = cfg or LLMConfig.from_env()
        self.sess = requests.Session()
        self.answers = answers
        self.validate_answer = validate_answer
        self.exclusive = None       # an ExclusiveColdStart (llm_exclusive.py): one request at a time, model reloaded
        self.last_reply: Dict[str, Any] = {}

    # -- Public --------------------------------------------------------
    @classmethod
    def from_env(cls) -> "LLMClient":
        """Build a client whose config is read from the environment."""
        return cls(LLMConfig.from_env())

    def chat_json(self, system: str, user: str,
                  temperature: Optional[float] = None,
                  reasoning: bool = False, *, image_jpeg: Optional[bytes] = None,
                  max_tokens: Optional[int] = None,
                  images_jpeg: Optional[Sequence[bytes]] = None, validate_answer=None) -> Dict[str, Any]:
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
        text = self.chat_text(system, user, temperature, reasoning=reasoning, image_jpeg=image_jpeg,
                              max_tokens=max_tokens, images_jpeg=images_jpeg, validate_answer=validate_answer)
        return _best_effort_json(text)

    def chat_text(self, system: str, user: str,
                  temperature: Optional[float] = None,
                  reasoning: bool = False, *, image_jpeg: Optional[bytes] = None,
                  max_tokens: Optional[int] = None,
                   images_jpeg: Optional[Sequence[bytes]] = None, validate_answer=None) -> str:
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
            if len(frames) == 1:                 # one image is the single-image request, replay key included
                image_jpeg, frames = frames[0], None
        cap = (self.cfg.reasoning_max_tokens if reasoning else self.cfg.max_tokens) if max_tokens is None else max_tokens
        route = _Route(model=self.cfg.reasoning_model if reasoning else self.cfg.model,
                       timeout_s=self.cfg.reasoning_timeout_s if reasoning else self.cfg.timeout_s,
                       max_tokens=cap,
                       num_ctx=int(self.cfg.reasoning_num_ctx) if reasoning else self.cfg.num_ctx)
        ollama = self.cfg.backend == "ollama"
        if not ollama and self.cfg.backend not in ("openai", "openai-compat"):
            raise ValueError(f"Unknown LLM_BACKEND: {self.cfg.backend!r}")
        key = entry = None
        validate = self.validate_answer if validate_answer is None else validate_answer
        if self.answers is not None:
            digest = hashlib.sha256(image_jpeg).hexdigest() if image_jpeg is not None else None
            if frames is not None:               # several images: one digest over theirs, in order
                digest = hashlib.sha256("".join(hashlib.sha256(f).hexdigest() for f in frames).encode()).hexdigest()
            think = self.cfg.vision_think if ollama and digest is not None else None
            key = request_key(self.cfg.backend, route.model, system, user, t, self.cfg.seed if ollama else None,
                              route.num_ctx if ollama else None, route.max_tokens, scope=self.answers.scope,
                              image_sha256=digest, think=think)
            entry = {"route": "reasoning" if reasoning else "default", "model": route.model, "system": system,
                     "user": user}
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
        self.last_reply = {}
        image = base64.b64encode(image_jpeg).decode("ascii") if image_jpeg is not None else None
        chat = self._ollama_chat if ollama else self._openai_chat
        if frames is not None:
            text = chat(system, user, t, route, images=[base64.b64encode(f).decode("ascii") for f in frames])
        else:
            text = chat(system, user, t, route, image=image) if image is not None else chat(system, user, t, route)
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

    def ping(self) -> bool:
        """Return True if the server answers. Never raises."""
        try:
            if self.cfg.backend == "ollama":
                r = self.sess.get(f"{self.cfg.base_url}/api/tags",
                                  timeout=3.0)
                return r.status_code == 200
            r = self.sess.get(f"{self.cfg.base_url}/models",
                              headers=self._auth_header(), timeout=3.0)
            # Many servers return 401 on /models unauthenticated — that
            # still means "reachable".
            return r.status_code in (200, 401)
        except requests.RequestException:
            return False

    # -- Backends ------------------------------------------------------
    def _ollama_chat(self, system: str, user: str, temperature: float,
                     route: "_Route", image: Optional[str] = None,
                     images: Optional[Sequence[str]] = None) -> str:
        url = f"{self.cfg.base_url}/api/chat"
        options = {"temperature": temperature,
                   "num_predict": int(route.max_tokens)}
        if route.num_ctx is not None:
            options["num_ctx"] = int(route.num_ctx)
        if self.cfg.seed is not None:
            options["seed"] = int(self.cfg.seed)
        if self.cfg.num_gpu is not None:
            options["num_gpu"] = int(self.cfg.num_gpu)
        if self.cfg.num_batch is not None:
            options["num_batch"] = self.cfg.num_batch
        payload = {
            "model": route.model,
            "stream": False,
            "format": "json",             # ask Ollama to enforce JSON
            "keep_alive": str(self.cfg.keep_alive),
            "options": options,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        pictures = [image] if image is not None else list(images or ())
        if pictures:
            payload["messages"][1]["images"] = pictures
            if self.cfg.vision_think is not None:
                payload["think"] = self.cfg.vision_think
        if self.exclusive is not None:
            with self.exclusive.held():
                self.exclusive.unload(self.sess, self.cfg.base_url, route.model)
                r = self._post_with_retry(url, payload, timeout_s=route.timeout_s)
        else:
            r = self._post_with_retry(url, payload, timeout_s=route.timeout_s)
        data = r.json()
        self.last_reply = {k: data.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration",
                                                     "load_duration", "prompt_eval_duration", "eval_duration")}
        # Ollama's reply: {"message": {"role":"assistant","content":"..."}}
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as e:
            raise RuntimeError(f"unexpected Ollama reply: {data}") from e
        if not isinstance(content, str):
            raise ValueError("Ollama message has no text content")
        _refuse_truncation(data, len(system) + len(user), route.num_ctx)
        return content

    def _openai_chat(self, system: str, user: str, temperature: float,
                     route: "_Route", image: Optional[str] = None,
                     images: Optional[Sequence[str]] = None) -> str:
        url = f"{self.cfg.base_url}/chat/completions"
        payload = {
            "model": route.model,
            "temperature": temperature,
            "max_tokens": int(route.max_tokens),
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        pictures = [image] if image is not None else list(images or ())
        if pictures:
            payload["messages"][1]["content"] = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + picture}}
                for picture in pictures]
        r = self._post_with_retry(url, payload,
                                  extra_headers=self._auth_header(),
                                  timeout_s=route.timeout_s)
        data = r.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"unexpected OpenAI-compat reply: {data}") from e
        if not isinstance(content, str):
            raise ValueError("OpenAI-compatible message has no text content")
        return content

    # -- HTTP plumbing -------------------------------------------------
    def _auth_header(self) -> Dict[str, str]:
        if self.cfg.api_key:
            return {"Authorization": f"Bearer {self.cfg.api_key}"}
        return {}

    def _post_with_retry(self, url: str, payload: Dict[str, Any],
                         extra_headers: Optional[Dict[str, str]] = None,
                         tries: int = 2, timeout_s: Optional[float] = None):
        """POST ``payload``; a transient transport error is retried once, a timeout never.

        A request that ran into its timeout was not a blip: the model is
        still generating (or the server is wedged), and a second attempt
        costs the whole timeout again -- 20 minutes per node-oracle call at
        the reasoning route's 600 s (review of 2026-10-07). The caller's
        back-off handles a slow or dead service; here the timeout is final.
        """
        headers = {"Content-Type": "application/json"}
        if extra_headers:
            headers.update(extra_headers)
        timeout = self.cfg.timeout_s if timeout_s is None else float(timeout_s)
        last_err: Optional[Exception] = None
        for attempt in range(tries):
            try:
                r = self.sess.post(url, data=json.dumps(payload),
                                   headers=headers,
                                   timeout=timeout)
                r.raise_for_status()
                return r
            except requests.Timeout as e:
                raise RuntimeError(f"LLM request timed out after {timeout:.0f}s (not retried): {e}") from e
            except requests.RequestException as e:
                last_err = e
                if attempt + 1 < tries:
                    time.sleep(0.4)
        raise RuntimeError(f"LLM request failed after {tries} tries: {last_err}")


def _refuse_truncation(data: Dict[str, Any], prompt_chars: int, num_ctx: Optional[int]) -> None:
    """Raise when Ollama's counters show the prompt was cut or the window ran out.

    Ollama truncates a prompt that outgrows its window from the FRONT -- the
    system prompt's rules go first -- and says nothing; a reply to the tail of
    a prompt is a confident answer to a question nobody asked.

    Raises:
        RuntimeError: ``prompt_eval_count`` is under one token per
            :data:`TRUNCATION_CHARS_PER_TOKEN` characters of a prompt of at
            least :data:`TRUNCATION_MIN_CHARS`, or prompt plus reply filled
            the requested window.
    """
    prompt_tokens = data.get("prompt_eval_count")
    if not isinstance(prompt_tokens, int):
        return
    if prompt_chars >= TRUNCATION_MIN_CHARS and prompt_tokens * TRUNCATION_CHARS_PER_TOKEN < prompt_chars:
        raise RuntimeError("Ollama truncated the prompt: %d characters evaluated as %d tokens (window %s); "
                           "raise LLM_REASONING_NUM_CTX / LLM_NUM_CTX" % (prompt_chars, prompt_tokens, num_ctx))
    reply_tokens = data.get("eval_count")
    if num_ctx and isinstance(reply_tokens, int) and prompt_tokens + reply_tokens >= int(num_ctx):
        raise RuntimeError("Ollama filled its %d-token window (%d prompt + %d reply); the reply is cut"
                           % (int(num_ctx), prompt_tokens, reply_tokens))


@dataclass(frozen=True)
class _Route:
    """Which model a call goes to, and how long and how wide it may be."""

    model: str
    timeout_s: float
    max_tokens: int
    num_ctx: Optional[int] = None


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
            t = t[nl + 1:]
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
