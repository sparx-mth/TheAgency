"""Shared model discovery. Each backend declares its endpoint and wire keys."""

import requests


class HttpBackend:
    default_tag = ""
    endpoint: str
    collection: str
    model_key: str
    reachable: tuple

    def __init__(self, transport):
        self.transport = transport
        self.cfg = transport.cfg
        self.exclusive = None
        self.last_reply = {}

    def cache_options(self, route, has_image):
        return None, None, None

    def check_vision(self):
        """Backends without a capability endpoint rely on the image probe."""

    def ping(self):
        try:
            response = self.transport.sess.get(
                self.cfg.base_url + self.endpoint, headers=self.transport._auth_header(), timeout=3.0
            )
            return response.status_code in self.reachable
        except requests.RequestException:
            return False

    def health(self):
        cfg = self.cfg
        response = self.transport.sess.get(
            cfg.base_url.rstrip("/") + self.endpoint,
            headers=self.transport._auth_header(),
            timeout=min(5.0, cfg.timeout_s),
        )
        response.raise_for_status()
        models = response.json().get(self.collection, [])
        wanted = tuple(getattr(cfg, "models", lambda: (cfg.model,))())
        identity = {"models": {}}
        for model in wanted:
            names = {model}
            if self.default_tag and ":" not in model:
                names.add(model + self.default_tag)
            matches = [
                item for item in models if isinstance(item, dict) and item.get(self.model_key) in names
            ]
            if not matches:
                raise LookupError("Requested LLM model %r is not provisioned" % model)
            identity["models"][model] = {
                "digest": matches[0].get("digest"),
                "immutable_revision_exposed": bool(matches[0].get("digest")),
            }
            quant = (matches[0].get("details") or {}).get("quantization_level")
            if quant:
                identity["models"][model]["quantization"] = quant
        identity.update(
            model=cfg.model,
            reasoning_model=getattr(cfg, "reasoning_model", cfg.model),
            digest=identity["models"][cfg.model]["digest"],
            immutable_revision_exposed=identity["models"][cfg.model]["immutable_revision_exposed"],
        )
        return identity
