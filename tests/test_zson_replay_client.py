import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from sparx_agency.core.inference.answer_cache import LLMAnswerStore
from sparx_agency.core.inference.config import LLMConfig
from sparx_agency.core.inference.factory import create_client
from sparx_agency.core.inference.replay_client import (
    ReplayClient,
    ReplayError,
    create_replay,
)
from sparx_agency.core.planning.object_search.frontier_views.scoring import (
    frontier_probability,
)
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.replay_run import (
    ReplayAdapter,
)


def record(tmp_path, backend="ollama", content='{"probability":0.6}'):
    cfg = LLMConfig(
        backend=backend, model="test", reasoning_model="test", seed=17, num_ctx=8192
    )
    store = LLMAnswerStore(record_dir=tmp_path)
    client = create_client(cfg, answers=store)
    client.sess = Mock()
    message = {"content": content}
    client.sess.post.return_value.json.return_value = (
        {"message": message}
        if backend == "ollama"
        else {"choices": [{"message": message}]}
    )
    client.set_answer_scope("scene/1")
    client.chat_text("system", "chair", image_jpeg=b"jpeg")
    manifest = tmp_path / "run.json"
    method = dict(
        llm={"backend": backend},
        llm_answers=store.describe(),
        llm_identity={"model": "test", "digest": "weights"},
    )
    manifest.write_text(json.dumps({"config": {"method": method}}))
    return cfg, manifest


@pytest.mark.parametrize("backend", ["ollama", "openai", "openai-compat"])
def test_offline_roundtrip_without_session(tmp_path, monkeypatch, backend):
    cfg, manifest = record(tmp_path, backend)
    monkeypatch.setattr("requests.Session", lambda: pytest.fail("HTTP session created"))
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    client = create_replay(
        cfg, manifest, expected_digest="weights", validate_answer=frontier_probability
    )
    assert client.health()["mode"] == "strict-replay"
    client.set_answer_scope("scene/1")
    for _ in range(2):
        assert client.chat_json("system", "chair", image_jpeg=b"jpeg") == {
            "probability": 0.6
        }
    assert client.answer_stats()["replayed"] == 2
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_mismatch_is_fatal_and_never_calls_live_model(tmp_path, monkeypatch):
    cfg, manifest = record(tmp_path)
    monkeypatch.setattr("requests.Session", lambda: pytest.fail("HTTP session created"))
    client = ReplayAdapter(create_replay(cfg, manifest))
    for scope, prompt, image in [
        ("scene/2", "chair", b"jpeg"),
        ("scene/1", "bed", b"jpeg"),
        ("scene/1", "chair", b"other"),
    ]:
        client.set_answer_scope(scope)
        with pytest.raises(ObjNavInternalError, match="No recorded VLM answer"):
            client.chat_json("system", prompt, image_jpeg=image)
    assert client.answer_stats()["misses"] == 3
    assert client.answer_stats()["asked"] == 0
    changed = create_replay(replace(cfg, seed=18), manifest)
    changed.set_answer_scope("scene/1")
    with pytest.raises(ReplayError):
        changed.chat_json("system", "chair", image_jpeg=b"jpeg")


def test_rejects_wrong_identity_and_writable_store(tmp_path):
    cfg, manifest = record(tmp_path)
    with pytest.raises(ReplayError, match="digest"):
        create_replay(cfg, manifest, expected_digest="other")
    with pytest.raises(ReplayError, match="model"):
        create_replay(replace(cfg, model="other"), manifest)
    with pytest.raises(ValueError, match="replay-only"):
        ReplayClient(cfg, LLMAnswerStore(record_dir=tmp_path))


def test_invalid_probability_never_reaches_navigation(tmp_path):
    cfg, manifest = record(tmp_path, content='{"probability":2}')
    client = create_replay(cfg, manifest, validate_answer=frontier_probability)
    client.set_answer_scope("scene/1")
    with pytest.raises(ReplayError, match="Invalid recorded"):
        client.chat_json("system", "chair", image_jpeg=b"jpeg")


def test_launcher_scopes_factory_to_diagnostic_run(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import replay_run

    cfg, manifest = record(tmp_path)
    for name in ("LLM_ANSWERS_RECORD", "LLM_ANSWERS_REPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("requests.Session", lambda: pytest.fail("HTTP session created"))
    original = replay_run.llm.create_vlm

    def build(args, label_mapper):
        return SimpleNamespace(vlm_client=replay_run.llm.create_vlm(cfg)), {}

    def simulate(args):
        policy, info = runtime.build_policy(SimpleNamespace(agent="rpt"), None)
        assert info["publishable"] is False
        policy.vlm_client.set_answer_scope("scene/1")
        assert (
            policy.vlm_client.chat_json("system", "chair", image_jpeg=b"jpeg")[
                "probability"
            ]
            == 0.6
        )

    runtime = SimpleNamespace(build_policy=build, main=simulate)
    monkeypatch.setitem(vars(replay_run), "run", runtime)
    replay_run.main(["--reference-run", str(manifest)])
    assert replay_run.llm.create_vlm is original
