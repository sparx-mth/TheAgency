from __future__ import annotations

from typing import Optional, Sequence

from ..config import Route
from .http_backend import HttpBackend


class OpenAIBackend(HttpBackend):
    endpoint = "/models"
    collection = "data"
    model_key = "id"
    reachable = (200, 401)

    def complete(
        self,
        system: str,
        user: str,
        temperature: float,
        route: Route,
        image: Optional[str] = None,
        images: Optional[Sequence[str]] = None,
    ) -> str:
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
                for picture in pictures
            ]
        r = self.transport._post_with_retry(
            url, payload, extra_headers=self.transport._auth_header(), timeout_s=route.timeout_s
        )
        data = r.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"unexpected OpenAI-compat reply: {data}") from e
        if not isinstance(content, str):
            raise ValueError("OpenAI-compatible message has no text content")
        return content
