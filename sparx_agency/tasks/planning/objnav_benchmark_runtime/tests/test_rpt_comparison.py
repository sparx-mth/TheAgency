"""Paired end-to-end ObjectNav episodes: real factory, detector HTTP server, planners and action converter."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import threading

import numpy as np
import pytest

from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.topology.llm_client import LLMClient
from sparx_agency.core.planning.object_search.perception.target_prompts import target_stair_prompts
from sparx_agency.core.planning.objnav.labels.datasets.gibson import gibson_label_mapper
from sparx_agency.core.planning.objnav.relative_height import RelativeHeight
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.tasks.mapping.scene_graph.serve.detection_server import _ServerContext, _make_server
from sparx_agency.tasks.planning.objnav_benchmark_runtime.evaluation import run_evaluation
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.standard_inputs import STANDARD_INPUTS
from sparx_agency.tasks.planning.objnav_benchmark_runtime.policy_factory import build_policy, detector_vocabulary
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import model_provenance, model_report_rows
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_detector import HttpDetector
from sparx_agency.tasks.planning.objnav_benchmark_runtime.stub_llm import stub_reply
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_frame_log_run import building
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ground_truth_perception import arguments
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_runtime_boundaries import Response


class PromptedDetector:
    """Record the vocabulary at *inference*, not merely the labels sent back to a client."""

    def __init__(self, prompts):
        self.set_prompts(prompts)
        self.forwards = []

    def set_prompts(self, prompts):
        self.prompts = tuple(prompts)

    def detect(self, rgb):
        self.forwards.append(self.prompts)
        if "sink" not in self.prompts:
            return []
        h, w = rgb.shape[:2]
        return [Detection2D("sink", 0.9, (w//3, h//3, 2*w//3, 2*h//3), w, h)]


@contextmanager
def detector_server(vocabulary, backend="yolo_world", detector_config=None):
    detector = PromptedDetector(vocabulary)
    cfg = {"conf_thresh": 0.05} if detector_config is None else dict(detector_config)
    metadata = {"backend": backend, "checkpoint_sha256": "fixture", "detector_config": cfg}
    server = _make_server(_ServerContext(detector, "fixture", "cpu", vocabulary, metadata), "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield detector, "http://127.0.0.1:%d" % server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class ModelSession:
    def __init__(self, visual):
        self.visual = visual
        self.calls = []

    def get(self, url, **kwargs):
        assert url.endswith("/api/tags")
        return Response({"models": [{"name": n, "digest": n} for n in ("vision", "labels", "oracle")]})

    def post(self, url, data=None, **kwargs):
        if url.endswith("/api/show"):
            assert self.visual
            return Response({"capabilities": ["vision"]})
        payload = json.loads(data)
        system, user = payload["messages"]
        model = payload["model"]
        self.calls.append(model)
        if self.visual:
            assert model == "vision" and user["images"] and "Target object:" in user["content"]
            reply = {"probability": 0.55}
        else:
            assert "images" not in user and model in ("oracle", "labels")
            reply = stub_reply(system["content"], user["content"])
        return Response({"message": {"content": json.dumps(reply)}})


@pytest.mark.parametrize("agent,strict", [("rpt", True), ("rpt", False), ("rpt_room_llm", False)])
def test_both_factory_variants_finish_the_same_episodes(agent, strict, monkeypatch, tmp_path):
    visual = agent == "rpt"
    session = ModelSession(visual)
    init = LLMClient.__init__

    def bind_transport(client, *args, **kwargs):
        init(client, *args, **kwargs)
        client.sess = session

    monkeypatch.setattr(LLMClient, "__init__", bind_transport)
    monkeypatch.setenv("LLM_BACKEND", "ollama")
    monkeypatch.setenv("LLM_MODEL", "vision" if visual else "labels")
    monkeypatch.setenv("LLM_REASONING_MODEL", "oracle")
    for name in ("LLM_ANSWERS_RECORD", "LLM_ANSWERS_REPLAY", "LLM_EXCLUSIVE", "OBJNAV_FRAME_LOG_DIR"):
        monkeypatch.delenv(name, raising=False)
    mapper, env = gibson_label_mapper(), building(episodes=2)
    vocab = detector_vocabulary(agent, mapper)
    backend = "grounding_dino" if strict else "yolo_world"
    with detector_server(vocab, backend) as (engine, url):
        p, method = build_policy(arguments(agent=agent, detector_url=url, perception="service",
                                           standard_inputs=strict, detector_backend=backend), mapper,
                                 defaults={"map_size_m": 20.0})
        assert method["pipeline_variant"] == agent
        report = "\n".join(model_report_rows(model_provenance(method)))
        assert (("frontier VLM" in report) == visual) and (("LLM, room labels" in report) != visual)
        session.calls.clear()  # the assertions below are on episode decisions, not preflight
        config = {"method": method}
        if strict:
            config["policy_inputs"] = STANDARD_INPUTS
        summary = run_evaluation(env, p, mapper, output=tmp_path, config=config)
    rows = [json.loads(line) for line in (tmp_path / "episodes.jsonl").read_text().splitlines()]
    assert len(rows) == summary.overall.n_episodes == 2 and all(row["agent_error"] is None for row in rows)
    assert json.loads((tmp_path / "run.json").read_text())["config"]["method"]["pipeline_variant"] == agent
    if strict:
        assert p.episode.episode_id not in {row["episode_id"] for row in rows}
        assert not p.episode.metadata and p.frame_log.records["step_000000.jpg"].pose == AgentPose(0, 0)
        assert all(row["agent_info"]["rgbd_height"]["estimator"] == RelativeHeight.NAME for row in rows)
    for row in rows:
        info = row["agent_info"]["policy"]
        assert info["pipeline_variant"] == agent and info["plan_calls"] > 0
        assert not info["exploration_fallback"]["failures"]
    if visual:
        assert set(session.calls) == {"vision"} and p.frontiers.scores and p.solver.calls
        assert not any(hasattr(p, name) for name in ("graph", "landmarks", "doors", "peek", "loop", "supervisor", "pursuit", "_target_xy"))
        expected = [target_stair_prompts(mapper.target_labels(row["target_category"])) for row in rows for _ in range(row["steps"])]
        assert engine.forwards == expected and expected[0] != expected[-1]
    else:
        assert set(session.calls) == {"labels", "oracle"} and p.graph.queries and p.solver.calls
        assert p.graph.labels is not None and any(lm.class_name == "sink" for lm in p.landmarks.all_landmarks())
        assert set(engine.forwards) == {vocab} and not hasattr(p, "frontiers")


def test_two_workers_prompt_atomically_and_fixed_client_still_uses_all_classes():
    mapper = gibson_label_mapper()
    vocab = detector_vocabulary("rpt", mapper)
    with detector_server(vocab) as (engine, url):
        clients = [HttpDetector(url, vocab, expected_backend="yolo_world", episode_scoped=True) for _ in range(2)]
        scopes = [target_stair_prompts(mapper.target_labels(c)) for c in ("chair", "bed")]
        img = np.zeros((16, 16, 3), np.uint8)
        for client, prompts in zip(clients, scopes):
            client.set_episode_prompts(prompts)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda n: clients[n].detect(img), [0, 1]))
        assert set(engine.forwards) == set(scopes)
        assert HttpDetector(url, vocab).detect(img) == [] and engine.forwards[-1] == vocab
        assert clients[0].health()["classes"] == list(vocab)


def test_rpt_accepts_closed_open_and_validates_confirm_answers_when_enabled(monkeypatch, tmp_path):
    session = ModelSession(visual=True)
    init = LLMClient.__init__

    def bind_transport(client, *args, **kwargs):
        init(client, *args, **kwargs)
        client.sess = session

    monkeypatch.setattr(LLMClient, "__init__", bind_transport)
    monkeypatch.setenv("LLM_BACKEND", "ollama")
    monkeypatch.setenv("LLM_MODEL", "vision")
    record_path = tmp_path / "answers.jsonl"
    monkeypatch.setenv("LLM_ANSWERS_RECORD", str(record_path))
    for name in ("LLM_ANSWERS_REPLAY", "LLM_EXCLUSIVE", "OBJNAV_FRAME_LOG_DIR"):
        monkeypatch.delenv(name, raising=False)

    mapper = gibson_label_mapper()
    vocab = detector_vocabulary("rpt", mapper)
    cfg_path = tmp_path / "policy.json"
    cfg_path.write_text(json.dumps({"target_closing": {"vlm_confirm_stop": True}}))

    with detector_server(vocab, backend="closed_open") as (_engine, url):
        policy, method = build_policy(
            arguments(agent="rpt", detector_url=url, perception="service", standard_inputs=False,
                      detector_backend="closed_open", policy_config=cfg_path),
            mapper,
            defaults={"map_size_m": 20.0},
        )
        assert method["pipeline_variant"] == "rpt"
        assert policy.settings.target_closing.vlm_confirm_stop is True
        validator = policy.vlm_client.client.validate_answer
        assert validator({"probability": 0.55}) == pytest.approx(0.55)
        assert validator({"room": "bedroom", "choice": "bed", "confidence": 85}) == ("bedroom", "bed", 85)
        with pytest.raises(ValueError):
            validator({"room": "", "choice": "bed", "confidence": 85})
        with pytest.raises(ValueError):
            validator({"unrelated": 1})

        # Strict --standard-inputs still requires grounding_dino only; fixed-vocab dfine is refused for rpt.
        with pytest.raises(ValueError, match="episode-specific service prompts"):
            build_policy(arguments(agent="rpt", detector_url=url, perception="service",
                                   standard_inputs=True, detector_backend="closed_open"), mapper)
        with pytest.raises(ValueError, match="episode-specific service prompts"):
            build_policy(arguments(agent="rpt", detector_url=url, perception="service",
                                   standard_inputs=False, detector_backend="dfine"), mapper)


def test_closed_open_allows_independent_dfine_conf_and_preset_validates_v3(monkeypatch):
    from pathlib import Path

    session = ModelSession(visual=True)
    init = LLMClient.__init__

    def bind_transport(client, *args, **kwargs):
        init(client, *args, **kwargs)
        client.sess = session

    monkeypatch.setattr(LLMClient, "__init__", bind_transport)
    monkeypatch.setenv("LLM_BACKEND", "ollama")
    monkeypatch.setenv("LLM_MODEL", "vision")
    monkeypatch.setenv("LLM_MAX_TOKENS", "96")
    for name in ("LLM_ANSWERS_RECORD", "LLM_ANSWERS_REPLAY", "LLM_EXCLUSIVE", "OBJNAV_FRAME_LOG_DIR"):
        monkeypatch.delenv(name, raising=False)

    mapper = gibson_label_mapper()
    vocab = detector_vocabulary("rpt", mapper)
    preset = Path(__file__).resolve().parents[1] / "mp3d" / "sets" / "policy_frontier_v3.json"

    ok_cfg = {"conf_thresh": 0.05, "closed": {"conf_thresh": 0.50}, "open_vocab_config": {"conf_thresh": 0.05}}
    with detector_server(vocab, backend="closed_open", detector_config=ok_cfg) as (_engine, url):
        policy, _method = build_policy(
            arguments(agent="rpt", detector_url=url, perception="service", standard_inputs=False,
                      detector_backend="closed_open", policy_config=preset),
            mapper, defaults={"map_size_m": 20.0},
        )
        assert policy.settings.frontier_lifecycle.prompt_version == "boxed-frontier-context-v3"
        assert policy.settings.target_closing.vlm_confirm_stop is False
        validator = policy.vlm_client.client.validate_answer
        assert validator({"space": "hallway", "cues": "open door", "score": 72}) == pytest.approx(0.72)
        with pytest.raises(ValueError):
            validator({"probability": 0.55})

        # Default 32-token cap truncates v3 structured JSON replies and must fail fast.
        monkeypatch.setenv("LLM_MAX_TOKENS", "32")
        with pytest.raises(ValueError, match="LLM_MAX_TOKENS >= 64"):
            build_policy(
                arguments(agent="rpt", detector_url=url, perception="service", standard_inputs=False,
                          detector_backend="closed_open", policy_config=preset),
                mapper, defaults={"map_size_m": 20.0},
            )
        monkeypatch.setenv("LLM_MAX_TOKENS", "96")

    # Open-vocab branch above policy floor is still rejected even when closed branch is lower.
    bad_cfg = {"conf_thresh": 0.10, "closed": {"conf_thresh": 0.10}, "open_vocab_config": {"conf_thresh": 0.40}}
    with detector_server(vocab, backend="closed_open", detector_config=bad_cfg) as (_engine, url):
        with pytest.raises(RuntimeError, match="Detector emission threshold"):
            build_policy(
                arguments(agent="rpt", detector_url=url, perception="service", standard_inputs=False,
                          detector_backend="closed_open", policy_config=preset),
                mapper, defaults={"map_size_m": 20.0},
            )

