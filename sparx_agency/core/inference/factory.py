"""Assemble inference clients independently of the caller's domain."""

from .backends.http_transport import HttpTransport
from .backends.ollama_backend import OllamaBackend
from .backends.openai_backend import OpenAIBackend
from .config import LLMConfig
from .interfaces import ModelBackend
from .llm_client import LLMClient


def create_backend(transport: HttpTransport) -> ModelBackend:
    protocols = {"ollama": OllamaBackend, "openai": OpenAIBackend, "openai-compat": OpenAIBackend}
    protocol = transport.cfg.backend
    if protocol not in protocols:
        raise ValueError(f"Unknown LLM_BACKEND: {protocol!r}")
    return protocols[protocol](transport)


def create_client(config: LLMConfig, *, answers=None, validate_answer=None, exclusive=None) -> LLMClient:
    backend = create_backend(HttpTransport(config))
    backend.exclusive = exclusive
    return LLMClient(config, answers=answers, validate_answer=validate_answer, backend=backend)
