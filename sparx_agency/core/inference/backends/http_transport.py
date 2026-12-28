"""Shared authenticated HTTP and retry handling."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Optional

import requests


class HttpTransport:
    def __init__(self, cfg, session=None):
        self.cfg = cfg
        self.sess = session if session is not None else requests.Session()

    def _auth_header(self) -> Dict[str, str]:
        if getattr(self.cfg, "api_key", None):
            return {"Authorization": f"Bearer {self.cfg.api_key}"}
        return {}

    def _post_with_retry(
        self,
        url: str,
        payload: Dict[str, Any],
        extra_headers: Optional[Dict[str, str]] = None,
        tries: int = 2,
        timeout_s: Optional[float] = None,
    ):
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
                r = self.sess.post(url, data=json.dumps(payload), headers=headers, timeout=timeout)
                r.raise_for_status()
                return r
            except requests.Timeout as e:
                raise RuntimeError(f"LLM request timed out after {timeout:.0f}s (not retried): {e}") from e
            except requests.RequestException as e:
                last_err = e
                if attempt + 1 < tries:
                    time.sleep(0.4)
        raise RuntimeError(f"LLM request failed after {tries} tries: {last_err}")
