"""Contracts consumed by prompting clients and model adapters."""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, Sequence

from .config import Route


class ModelBackend(Protocol):
    last_reply: Dict[str, Any]
    exclusive: Any

    def complete(
        self,
        system: str,
        user: str,
        temperature: float,
        route: Route,
        image: Optional[str] = None,
        images: Optional[Sequence[str]] = None,
    ) -> str: ...
    def health(self) -> dict: ...
    def ping(self) -> bool: ...
    def check_vision(self) -> None: ...
    def cache_options(self, route: Route, has_image: bool) -> tuple: ...


class RoomReasoner(Protocol):
    """Text JSON completion, optionally routed to a reasoning model."""

    def chat_json(self, system: str, user: str, **kwargs: Any) -> Dict[str, Any]:
        """One completion, parsed as a JSON object."""
        ...


class VisualReasoner(Protocol):
    """Image-bearing JSON completion used by the live frontier search."""

    def chat_json(self, system: str, user: str, *, image_jpeg: bytes) -> Dict[str, Any]:
        """Answer the prompt about this JPEG, not a text-only version of the question."""
        ...
