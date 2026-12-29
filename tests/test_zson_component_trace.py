import json
import math
from types import SimpleNamespace

import pytest

from sparx_agency.core.planning.object_search.tests.fixtures import (
    AgentPose,
    FakeDetector,
    frame,
    make_policy,
)
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.tasks.planning.objnav_benchmark_runtime.component_compare import shared
from sparx_agency.tasks.planning.objnav_benchmark_runtime.component_trace import compare, panel, snapshot
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.component_run import ComponentRecorder, capture


def event(score=0.5, action="STOP"):
    row = dict(
        step=0,
        pose={},
        decision={"action": action},
        method={"search": {"frontier_nodes": [{"id": 1, "probability": score}]}},
    )
    return snapshot(row, "scene/1", "chair")


def test_score_change_is_not_an_action_change():
    diff = compare([event()], [event(0.6)])
    assert diff["vlm.output"] == 0 and "action.output" not in diff
    assert compare([event()], [event(action="TURN_LEFT")])["action.output"] == 0
    assert compare([event()], []) == {"length": 0}
    with pytest.raises(ValueError):
        compare([event()], [dict(event(), target="bed")])


def test_invalid_score_visible_in_log_and_panel():
    row = event(1.2)
    assert row["issues"] == ["invalid probability: 1"]
    assert panel(row).shape == (180, 1600, 3)


def test_comparison_stops_at_first_different_action():
    a = dict(
        event(),
        components={"action": {"output": "TURN_LEFT"}, "service:/blip2itm": {"output": [{"score": 0.25}]}},
    )
    b = event(action="TURN_RIGHT")
    b["components"]["blip"]["output"] = [{"score": 0.25}]
    result = shared([a, dict(a, step=1)], [b, dict(b, step=1)])
    assert result["first_action_difference"] == 0
    assert result["steps"][0]["blip_equal_at_4dp"] is True
    assert result["steps"][1]["blip_equal_at_4dp"] is None


def test_capture_restores_methods_after_exception():
    policy, _ = make_policy()
    original = policy.mapping.update
    with pytest.raises(RuntimeError, match="forced"):
        with capture(policy):
            raise RuntimeError("forced")
    assert policy.mapping.update == original


@pytest.mark.parametrize("video", [True, False])
def test_real_policy_component_recording(tmp_path, video):
    frames = []

    class Writer:
        def __init__(self, path, fps, *, size):
            assert size == (1600, 1080)

        def write(self, image):
            frames.append(image.shape)

        def close(self):
            pass

    policy, ep = make_policy(FakeDetector("bed"), warmed_up=False)
    recorder = ComponentRecorder(tmp_path, policy, video=video, writer_factory=Writer, frontier_clusters=True)
    recorder.begin(ep, frame(ep, 0), {})
    solver = policy.solver
    try:
        for i in range(policy.warmup_turns + 1):
            obs = frame(ep, i, depth=2.0, pose=AgentPose(0, 0, 0, math.radians(i * 30)))
            with capture(policy) as calls:
                recorder.calls = calls
                recorder.action_trace = {"http": []}
                cmd = policy.plan(obs)
                action = DiscreteAction.TURN_LEFT
                policy.notify_action(obs, action)
                recorder.decision(obs, SimpleNamespace(action=action, info={}), cmd)
        events = list(map(json.loads, (recorder.episode_dir / "components.jsonl").read_text().splitlines()))
        assert len(events) == policy.warmup_turns + 1
        if video:
            assert frames == [(1080, 1600, 3)] * len(events)
            assert (tmp_path / "latest.jpg").exists()
        assert all(e["calls"]["mapping"] for e in events)
        assert any(e["calls"].get("vlm") for e in events)
        assert events[-1]["calls"]["rpt"][0]["input"]["costs"]
        assert policy.solver is solver
    finally:
        recorder.close()
