import json
from unittest.mock import Mock

import pytest
import requests

from sparx_agency.core.inference.answer_cache import LLMAnswerStore
from sparx_agency.core.inference.backends.http_transport import HttpTransport
from sparx_agency.core.inference.backends.ollama_backend import OllamaBackend
from sparx_agency.core.inference.backends.openai_backend import OpenAIBackend
from sparx_agency.core.inference.config import LLMConfig, Route
from sparx_agency.core.inference.exclusive import ExclusiveColdStart
from sparx_agency.core.inference.factory import create_client
from sparx_agency.core.inference.interfaces import (
    ModelBackend,
    RoomReasoner,
    VisualReasoner,
)
from sparx_agency.core.inference.llm_client import LLMClient
from sparx_agency.core.inference.verified_client import VerifiedClient


def test_configuration_and_legacy_imports(monkeypatch):
    from sparx_agency.core.mapping.topology.llm_client import LLMClient as OldClient
    from sparx_agency.core.planning.object_search.interfaces import (
        VisualReasoner as OldVisual,
    )

    assert OldClient is LLMClient and OldVisual is VisualReasoner
    monkeypatch.setenv("LLM_BACKEND", " OpenAI-Compat ")
    monkeypatch.setenv("LLM_MODEL", "example")
    cfg = LLMConfig.from_env(vision=True)
    assert cfg.backend == "openai-compat" and cfg.model == "example"


@pytest.mark.parametrize(
    "protocol,expected",
    [("ollama", OllamaBackend), ("openai", OpenAIBackend), ("openai-compat", OpenAIBackend)],
)
def test_protocol_selection_and_jpeg_wire_contract(protocol, expected):
    client = create_client(LLMConfig(backend=protocol, model="example", reasoning_model="example"))
    assert isinstance(client.backend, expected)
    client.sess = Mock()
    message = {"content": '{"value": 3}'}
    ollama = protocol == "ollama"
    client.sess.post.return_value.json.return_value = (
        {"message": message} if ollama else {"choices": [{"message": message}]}
    )
    visual: VisualReasoner = client
    assert visual.chat_json("instructions", "query", image_jpeg=b"abc") == {"value": 3}
    args, kwargs = client.sess.post.call_args
    assert args[0].endswith("/api/chat" if ollama else "/chat/completions")
    payload = json.loads(kwargs["data"])
    assert payload["model"] == "example"
    user = payload["messages"][1]
    if ollama:
        assert user["images"] == ["YWJj"]
    else:
        assert user["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,YWJj"


def test_factory_rejects_unknown_protocol():
    with pytest.raises(ValueError, match="Unknown LLM_BACKEND"):
        create_client(LLMConfig(backend="unsupported"))


def test_injected_backend_routes_text_and_replays_without_transport(tmp_path):
    backend = Mock(spec=ModelBackend)
    backend.cache_options.return_value = (None, None, None)
    backend.complete.return_value = '{"answer": 2}'
    cfg = LLMConfig(reasoning_model="reasoner")
    room: RoomReasoner = LLMClient(cfg, LLMAnswerStore(record_dir=tmp_path), backend=backend)
    assert room.chat_json("s", "u", reasoning=True) == {"answer": 2}
    route = backend.complete.call_args.args[3]
    assert isinstance(route, Route) and route.model == "reasoner"
    replay = LLMClient(cfg, LLMAnswerStore(replay_dirs=[tmp_path]), backend=backend)
    assert replay.chat_json("s", "u", reasoning=True) == {"answer": 2}
    backend.complete.assert_called_once()


def test_transport_retries_connection_failure_but_not_timeout(monkeypatch):
    monkeypatch.setattr("sparx_agency.core.inference.backends.http_transport.time.sleep", lambda _: None)
    session = Mock()
    transport = HttpTransport(LLMConfig(), session)
    session.post.side_effect = [requests.ConnectionError(), requests.Timeout()]
    with pytest.raises(RuntimeError, match="not retried"):
        transport._post_with_retry("http://localhost", {})
    assert session.post.call_count == 2


def test_verified_client_rejects_drift_before_completion():
    raw = create_client(LLMConfig(backend="openai", model="m", reasoning_model="m"))
    raw.sess = Mock()
    raw.sess.get.return_value.json.side_effect = [{"data": [{"id": "m", "digest": d}]} for d in ("a", "b")]
    verified = VerifiedClient(raw)
    assert verified.health()["digest"] == "a"
    with pytest.raises(RuntimeError, match="changed"):
        verified.chat_json("s", "u")
    raw.sess.post.assert_not_called()


def test_exclusive_releases_lock_on_failure(tmp_path):
    import fcntl

    path = tmp_path / "service.lock"
    lock = ExclusiveColdStart(path)
    with path.open("a") as other:
        with pytest.raises(RuntimeError, match="interrupted"):
            with lock.held():
                with pytest.raises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                raise RuntimeError("interrupted")
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
