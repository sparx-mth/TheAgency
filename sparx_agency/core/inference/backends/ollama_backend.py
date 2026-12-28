from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from ..config import Route
from .http_backend import HttpBackend

#: A prompt Ollama evaluated at fewer tokens than one per this many characters was cut. English prompts of
#: the node oracle run at 3.7-4.0 characters per token under the Qwen tokenizer; the 2026-10-28 sweep's
#: silently truncated oracle prompt read 7.8 (16,015 characters as 2,050 tokens in a 4,096 window).
TRUNCATION_CHARS_PER_TOKEN = 6.0
#: Below this many prompt characters the template's own tokens dominate and the ratio says nothing.
TRUNCATION_MIN_CHARS = 2000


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
        raise RuntimeError(
            "Ollama truncated the prompt: %d characters evaluated as %d tokens (window %s); "
            "raise LLM_REASONING_NUM_CTX / LLM_NUM_CTX" % (prompt_chars, prompt_tokens, num_ctx)
        )
    reply_tokens = data.get("eval_count")
    if num_ctx and isinstance(reply_tokens, int) and prompt_tokens + reply_tokens >= int(num_ctx):
        raise RuntimeError(
            "Ollama filled its %d-token window (%d prompt + %d reply); the reply is cut"
            % (int(num_ctx), prompt_tokens, reply_tokens)
        )


class OllamaBackend(HttpBackend):
    endpoint = "/api/tags"
    collection = "models"
    model_key = "name"
    default_tag = ":latest"
    reachable = (200,)

    def cache_options(self, route, has_image):
        return self.cfg.seed, route.num_ctx, self.cfg.vision_think if has_image else None

    def check_vision(self):
        cfg = self.cfg
        response = self.transport.sess.post(
            cfg.base_url + "/api/show", json={"model": cfg.model}, timeout=min(10.0, cfg.timeout_s)
        )
        response.raise_for_status()
        capabilities = response.json().get("capabilities")
        if capabilities is not None and "vision" not in capabilities:
            raise ValueError("the configured Ollama model does not advertise vision")

    def complete(
        self,
        system: str,
        user: str,
        temperature: float,
        route: Route,
        image: Optional[str] = None,
        images: Optional[Sequence[str]] = None,
    ) -> str:
        url = f"{self.cfg.base_url}/api/chat"
        options = {"temperature": temperature, "num_predict": int(route.max_tokens)}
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
            "format": "json",  # ask Ollama to enforce JSON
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
                self.exclusive.unload(self.transport.sess, self.cfg.base_url, route.model)
                r = self.transport._post_with_retry(url, payload, timeout_s=route.timeout_s)
        else:
            r = self.transport._post_with_retry(url, payload, timeout_s=route.timeout_s)
        data = r.json()
        self.last_reply = {
            k: data.get(k)
            for k in (
                "prompt_eval_count",
                "eval_count",
                "total_duration",
                "load_duration",
                "prompt_eval_duration",
                "eval_duration",
            )
        }
        # Ollama's reply: {"message": {"role":"assistant","content":"..."}}
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as e:
            raise RuntimeError(f"unexpected Ollama reply: {data}") from e
        if not isinstance(content, str):
            raise ValueError("Ollama message has no text content")
        _refuse_truncation(data, len(system) + len(user), route.num_ctx)
        return content
