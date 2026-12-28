"""Verify provisioned models and reject revision drift before each prompt."""

from __future__ import annotations

from urllib.parse import urlsplit

from .backends.http_transport import HttpTransport
from .factory import create_backend


def public_service_url(url):
    """Reject credentials in a URL that will be written to run metadata."""
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Use an HTTP(S) service URL without credentials, query, or fragment; "
            "keep the LLM key in LLM_API_KEY"
        )
    return url.rstrip("/")


class VerifiedClient:
    error_type = RuntimeError

    def __init__(self, client, *, expected_digest=None):
        self.expected_digest = expected_digest
        self.client = client
        self.identity = None
        public_service_url(client.cfg.base_url)

        self.backend = getattr(client, "backend", None)
        if self.backend is None:
            self.backend = create_backend(HttpTransport(client.cfg, client.sess))

    def health(self):
        try:
            identity = self.backend.health()
        except LookupError as exc:
            raise self.error_type(str(exc)) from exc
        cfg = self.client.cfg
        if self.expected_digest and identity["digest"] != self.expected_digest:
            raise self.error_type(f"Cannot verify requested VLM digest for {cfg.model}")
        if self.identity is not None and identity != self.identity:
            raise self.error_type("LLM model revision changed during evaluation")
        self.identity = identity
        return identity

    def chat_json(self, *args, **kwargs):
        self.health()
        return self.client.chat_json(*args, **kwargs)

    def set_answer_scope(self, scope):
        """Forwarded to the wrapped client's answer store, when it keeps one."""
        forward = getattr(self.client, "set_answer_scope", None)
        if forward is not None:
            forward(scope)

    def answer_stats(self):
        """The wrapped client's answer-store counters, or None."""
        stats = getattr(self.client, "answer_stats", None)
        return stats() if stats is not None else None
