"""Several images in one request: ``LLMClient.chat_json(images_jpeg=...)`` on both backends, and its replay key."""
from __future__ import annotations

import base64
import json

import pytest

from sparx_agency.core.mapping.topology.llm_answer_cache import LLMAnswerStore
from sparx_agency.core.mapping.topology.llm_client import LLMClient, LLMConfig


class _Reply:
    def __init__(self, payload):
        self.payload, self.status_code = payload, 200

    def json(self):
        return self.payload

    def raise_for_status(self):
        return None


class _Session:
    """Answers every POST with the backend's envelope around ``{"answer": "True"}`` and keeps the payloads."""

    def __init__(self, backend: str) -> None:
        self.backend, self.payloads = backend, []

    def post(self, url, data=None, headers=None, timeout=None):
        self.payloads.append(json.loads(data))
        text = '{"answer": "True"}'
        if self.backend == "ollama":
            return _Reply({"message": {"role": "assistant", "content": text}})
        return _Reply({"choices": [{"message": {"content": text}}]})


def _client(backend: str, answers=None) -> LLMClient:
    client = LLMClient(LLMConfig(backend=backend, model="vl", reasoning_model="vl", seed=17), answers=answers)
    client.sess = _Session(backend)
    return client


def test_several_images_travel_as_separate_images_of_one_user_message_on_both_backends():
    frames = [b"first", b"second", b"third"]
    encoded = [base64.b64encode(frame).decode("ascii") for frame in frames]
    ollama = _client("ollama")
    assert ollama.chat_json("s", "u", images_jpeg=frames, max_tokens=64) == {"answer": "True"}
    assert ollama.sess.payloads[0]["messages"][1]["images"] == encoded
    assert ollama.sess.payloads[0]["options"]["num_predict"] == 64
    openai = _client("openai-compat")
    openai.chat_json("s", "u", images_jpeg=frames)
    content = openai.sess.payloads[0]["messages"][1]["content"]
    assert content[0] == {"type": "text", "text": "u"}
    assert [part["image_url"]["url"] for part in content[1:]] == ["data:image/jpeg;base64," + e for e in encoded]


def test_one_image_in_the_list_is_the_single_image_request_and_misuse_is_refused():
    listed, single = _client("ollama"), _client("ollama")
    listed.chat_json("s", "u", images_jpeg=[b"only"])
    single.chat_json("s", "u", image_jpeg=b"only")
    assert listed.sess.payloads == single.sess.payloads
    with pytest.raises(ValueError, match="not both"):
        listed.chat_json("s", "u", image_jpeg=b"a", images_jpeg=[b"b"])
    with pytest.raises(ValueError, match="at least one image"):
        listed.chat_json("s", "u", images_jpeg=[])
    text_only = _client("ollama")
    text_only.chat_json("s", "u")
    assert "images" not in text_only.sess.payloads[0]["messages"][1]


def test_a_multi_image_answer_is_replayed_for_the_same_images_in_the_same_order_only(tmp_path):
    store = LLMAnswerStore(record_dir=tmp_path / "answers")
    client = _client("ollama", store)
    client.chat_json("s", "u", images_jpeg=[b"a", b"b"])
    client.chat_json("s", "u", images_jpeg=[b"a", b"b"])
    assert len(client.sess.payloads) == 1, "the second request is answered from the store"
    client.chat_json("s", "u", images_jpeg=[b"b", b"a"])
    client.chat_json("s", "u", image_jpeg=b"a")
    assert len(client.sess.payloads) == 3, "another order, or one image, is another question"


def test_request_local_schema_never_weakens_frontier_or_accepts_invalid_replay(tmp_path):
    from sparx_agency.core.planning.object_search.closing.pigeon_prompts import validate_verdict
    from sparx_agency.core.planning.object_search.frontier_views.scoring import frontier_probability

    store = LLMAnswerStore(record_dir=tmp_path)
    client = _client("ollama", store)
    client.validate_answer = frontier_probability
    client.chat_json("verify", "chair", validate_answer=lambda result: validate_verdict(result, "final_check"))
    with pytest.raises(ValueError):
        client.chat_json("frontier", "chair")
    with pytest.raises(ValueError):
        client.chat_json("verify", "chair")  # same key as the first request, read from replay
    assert store.stats["recorded"] == 1 and len(client.sess.payloads) == 2
