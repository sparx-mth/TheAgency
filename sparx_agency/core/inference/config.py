"""Model selection, generation settings and environment parsing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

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
    num_batch: Optional[int] = None  # Ollama prefill tokens per batch, not concurrent requests
    vision_think: Optional[bool] = None  # Ollama image requests only; None preserves the model default.

    def __post_init__(self) -> None:
        if not str(self.reasoning_model).strip():
            self.reasoning_model = self.model
        if self.num_ctx is None and self.reasoning_model == self.model:
            self.num_ctx = int(self.reasoning_num_ctx)  # one model, one window: see ``num_ctx``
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
            num_ctx=int(ctx) if ctx else None,
            num_batch=int(batch) if batch else None,
            vision_think=None if not think else think == "1",
        )

    def models(self) -> Tuple[str, ...]:
        """Every model this config names, deduplicated -- what a health check must find provisioned."""
        return tuple(dict.fromkeys((self.model, self.reasoning_model)))


@dataclass(frozen=True)
class Route:
    """Which model a call goes to, and how long and how wide it may be."""

    model: str
    timeout_s: float
    max_tokens: int
    num_ctx: Optional[int] = None
