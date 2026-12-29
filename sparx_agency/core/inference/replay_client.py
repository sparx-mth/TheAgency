"""Strict, offline replay of single-JPEG VisualReasoner requests."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from .answer_cache import LLMAnswerStore, request_key
from .config import LLMConfig
from .llm_client import _best_effort_json


class ReplayError(Exception):
    """A regression mismatch, not a transient inference service failure."""


class ReplayClient:
    def __init__(
        self,
        config: LLMConfig,
        answers: LLMAnswerStore,
        *,
        identity=None,
        expected_digest=None,
        validate_answer=None,
    ):
        if answers.record_dir is not None or not answers.replay_dirs or not answers.loaded:
            raise ValueError("Strict replay requires a nonempty replay-only answer store")
        if config.backend not in ("ollama", "openai", "openai-compat"):
            raise ValueError("Unknown replay backend")
        self.cfg = replace(config, api_key="")
        self.answers = answers
        self.validate_answer = validate_answer
        self.identity = deepcopy(identity) if identity is not None else {"model": config.model}
        if self.identity.get("model") != config.model:
            raise ReplayError("Recorded VLM model mismatch")
        if expected_digest and self.identity.get("digest") != expected_digest:
            raise ReplayError("Recorded VLM digest missing or different")
        self.identity["mode"] = "strict-replay"
        self._scope = None
        self._hits = 0
        self._misses = 0

    def health(self):
        return deepcopy(self.identity)

    def set_answer_scope(self, scope):
        self._scope = scope

    def answer_stats(self):
        return dict(replayed=self._hits, misses=self._misses, asked=0, repeated=0, recorded=0)

    def chat_json(self, system: str, user: str, *, image_jpeg: bytes) -> dict:
        cfg = self.cfg
        ollama = cfg.backend == "ollama"
        key = request_key(
            cfg.backend,
            cfg.model,
            system,
            user,
            cfg.temperature,
            cfg.seed if ollama else None,
            cfg.num_ctx if ollama else None,
            cfg.max_tokens,
            scope=self._scope,
            image_sha256=hashlib.sha256(image_jpeg).hexdigest(),
            think=cfg.vision_think if ollama else None,
        )
        raw = self.answers.get(key)
        if raw is None:
            self._misses += 1
            raise ReplayError(f"No recorded VLM answer: episode={self._scope!r} key={key}")
        try:
            if not isinstance(raw, str):
                raise ValueError("Expected recorded reply text")
            reply = _best_effort_json(raw)
            if not isinstance(reply, dict):
                raise ValueError("Expected a JSON object")
            if self.validate_answer is not None:
                self.validate_answer(reply)
        except (TypeError, ValueError, KeyError) as exc:
            raise ReplayError(f"Invalid recorded VLM answer: episode={self._scope!r} key={key}") from exc
        self._hits += 1
        return reply


def create_replay(config: LLMConfig, manifest, *, expected_digest=None, validate_answer=None) -> ReplayClient:
    """Bind the source run's identity to its own recorded shards, never a live client."""
    method = json.loads(Path(manifest).read_text(encoding="utf-8"))["config"]["method"]
    if method["llm"]["backend"] != config.backend:
        raise ReplayError("Recorded VLM backend mismatch")
    folder = method["llm_answers"]["record"]
    if not folder:
        raise ReplayError("Reference run did not record answers")
    store = LLMAnswerStore(replay_dirs=[Path(folder)])
    return ReplayClient(
        config,
        store,
        identity=method["llm_identity"],
        expected_digest=expected_digest,
        validate_answer=validate_answer,
    )
