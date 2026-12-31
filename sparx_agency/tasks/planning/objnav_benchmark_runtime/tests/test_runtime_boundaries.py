"""Dataset-free import, embodiment, RGB-D and service-identity contracts."""
import ast
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sparx_agency.core.mapping.depth.depth_holes import DepthHoleFill
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError, ObservationError
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.env import HabitatObjNavEnv
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.simulator import HabitatRGBDSimulator, habitat_pose, metric_depth
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_detector import HttpDetector
from sparx_agency.core.planning.object_search.settings import RPTSettings
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.llm import VerifiedLLMClient, public_service_url
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.fixtures import camera, actions


def test_runtime_has_no_dataset_specific_imports():
    root = Path(__file__).resolve().parents[1]
    shared = list(root.glob("*.py"))
    shared += list((root / "services").rglob("*.py")) + list((root / "habitat").rglob("*.py"))
    for path in shared:
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                     else [a.name for a in node.names] if isinstance(node, ast.Import) else [])
            assert not any(".gibson" in n or ".datasets." in n for n in names), path


def test_imports_do_not_load_simulators_models_or_native_ompl():
    root = next(p for p in Path(__file__).resolve().parents if (p / "sparx_agency").is_dir())
    code = '''
import importlib.abc, sys
attempts = []
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"ompl", "habitat_sim", "torch", "ai2thor"}:
            attempts.append(fullname)
            raise ImportError("Forbidden optional import")
sys.meta_path.insert(0, Guard())
from sparx_agency.core.planning.planners import WeightedAStarPlanner2D
from sparx_agency.tasks.planning.objnav_benchmark_runtime import evaluation
from sparx_agency.core.planning.object_search.policy import RPTSearchPolicy
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat import simulator, smoke
assert not attempts, attempts
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=root, text=True,
                            capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_robot_geometry_is_required_and_not_derived_from_camera_height():
    # The shared core's RPTSettings carries defaults so both tasks share one
    # definition; each task's run.py overrides embodiment from its protocol.
    # Physical inflation can never be relaxed below the body radius.
    with pytest.raises(ValueError):
        RPTSettings(body_radius_m=0.3, preferred_clearance_m=0.2)
    with pytest.raises(TypeError):
        HabitatRGBDSimulator(camera(), actions(), 0.2, False)
    bridge = HabitatRGBDSimulator(camera(), actions(), 0.2, False, height_m=0.7)
    assert bridge.height_m == 0.7 and bridge.camera.height_m == 1.0
    with pytest.raises(ValueError):
        HabitatRGBDSimulator(camera(), actions(), 0.2, False, height_m=float("nan"))


def test_bridge_accepts_depth_hole_policy_alongside_body_height():
    holes = object()
    bridge = HabitatRGBDSimulator(camera(), actions(), 0.2, False, height_m=0.7, depth_holes=holes)
    assert bridge.depth_holes is holes
    assert HabitatRGBDSimulator(camera(), actions(), 0.2, False, height_m=0.7).depth_holes is None


def test_habitat_pose_and_depth_conversion_use_shared_units():
    pose = habitat_pose((1, 2, 3), np.eye(3), np.eye(3))
    assert (pose.x, pose.y, pose.z, pose.yaw) == (-3, -1, 2, 0)
    left = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    assert habitat_pose((0, 0, 0), left, left).yaw == pytest.approx(np.pi / 2)
    values = metric_depth(np.array([[0, 0.1, 1, 5]], np.float32), camera())
    assert np.isnan(values[0, :2]).all() and values[0, 2] == 1 and np.isinf(values[0, 3])


def test_hole_provenance_follows_the_current_frame_only():
    """Expose interpolation provenance, not new depth or annotation data. O(pixels)."""
    cam = camera()
    bridge = HabitatRGBDSimulator(cam, actions(), .2, False, height_m=.7, depth_holes=DepthHoleFill())
    env = SimpleNamespace(_simulator=bridge, _camera=cam, _episode=SimpleNamespace(target_category='chair'),
                          _ground_truth=None, _steps=0)
    rgb = np.zeros((480, 640, 3), np.uint8)
    raw = np.full((480, 640, 1), 2., np.float32)
    raw[100:120, 120:150] = 0.
    raw[5, 6] = cam.max_depth_m
    depth = bridge.decode_depth(raw)
    obs = HabitatObjNavEnv._observation_from(env, (rgb, depth, AgentPose(0., 0.)))
    assert obs.depth_m is depth and np.isinf(depth[5, 6]) and depth[110, 130] == 2.
    assert np.array_equal(obs.depth_filled, raw[..., 0] == 0.)
    assert bridge.depth_hole_stats['pixels_filled'] == 600
    bridge.decode_depth(np.full((480, 640), 1., np.float32))
    assert bridge.last_depth_filled is None and obs.depth_filled.sum() == 600
    for wrong in [np.ones((480, 640), dtype=np.float32), np.ones((1, 1), dtype=bool)]:
        bridge.last_depth_filled = wrong
        with pytest.raises(ObservationError, match='depth_filled'):
            HabitatObjNavEnv._observation_from(env, (rgb, depth, AgentPose(0., 0.)))


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_detector_pins_atomic_vocabulary_and_checkpoint_identity():
    detector = HttpDetector("http://localhost:8092", ("chair",))
    metadata = {"checkpoint_sha256": "test", "detector_config": {"conf_thresh": 0.25}}
    health = {"ok": True, "model": "test", "device": "cpu", "classes": ["chair"], "metadata": metadata}
    reply = {"h": 8, "w": 8, "classes": ["chair"], "metadata": metadata, "detections": []}
    detector.session = SimpleNamespace(get=lambda *a, **k: Response(health),
                                       post=lambda *a, **k: Response(reply))
    assert detector.detect(np.zeros((8, 8, 3), np.uint8)) == []
    reply["classes"] = ["bed"]
    with pytest.raises(ObjNavInternalError, match="reconfigured"):
        detector.detect(np.zeros((8, 8, 3), np.uint8))
    health["metadata"] = dict(metadata, checkpoint_sha256="changed")
    with pytest.raises(ObjNavInternalError, match="changed"):
        detector.health()


def test_llm_readiness_is_requested_model_not_just_live_port():
    cfg = SimpleNamespace(backend="ollama", base_url="http://localhost:11434", timeout_s=3, model="test-model")
    payload = {"models": []}
    raw = SimpleNamespace(cfg=cfg, sess=SimpleNamespace(get=lambda *a, **k: Response(payload)),
                          _auth_header=lambda: {}, chat_json=lambda *a, **k: {"ok": True})
    client = VerifiedLLMClient(raw)
    with pytest.raises(ObjNavInternalError, match="not provisioned"):
        client.health()
    payload["models"] = [{"name": "test-model:latest", "digest": "one"}]
    assert client.health()["immutable_revision_exposed"]
    payload["models"] = [{"name": "test-model:latest", "digest": "two"}]
    with pytest.raises(ObjNavInternalError, match="changed"):
        client.chat_json("system", "user")


def test_the_preflight_probe_asks_the_server_never_the_answer_store(tmp_path):
    from sparx_agency.core.mapping.topology.llm_answer_cache import LLMAnswerStore
    from sparx_agency.core.mapping.topology.llm_client import LLMClient, LLMConfig
    asked = []

    import json

    def post(url, data=None, **kwargs):
        if url.endswith("/api/show"):
            return Response({"capabilities": ["completion", "vision"]})
        asked.append(json.loads(data)["messages"][1])
        return Response({"message": {"content": '{"probability": 0.42}'}})

    store = LLMAnswerStore(record_dir=tmp_path)
    raw = LLMClient(LLMConfig(model="m", reasoning_model="m"), answers=store)
    raw.sess = SimpleNamespace(post=post)
    VerifiedLLMClient(raw).probe()
    assert len(asked) == 1 and len(asked[0]["images"]) == 1 and raw.answers is store
    assert store.stats == {"replayed": 0, "repeated": 0, "asked": 0, "recorded": 0}
    assert not list(tmp_path.glob("answers-*.jsonl")), "nothing of the probe enters the run's recorded answers"


def test_a_provisioned_text_model_cannot_pass_the_visual_preflight():
    from sparx_agency.core.mapping.topology.llm_client import LLMClient, LLMConfig
    raw = LLMClient(LLMConfig(model="text-only"))
    raw.sess = SimpleNamespace(post=lambda *a, **kw: Response({"capabilities": ["completion"]}))
    with pytest.raises(ObjNavInternalError, match="does not advertise vision"):
        VerifiedLLMClient(raw).probe()


@pytest.mark.parametrize("url", ["http://user:secret@host", "http://host?key=secret", "file:///tmp/model"])
def test_service_urls_do_not_leak_credentials(url):
    with pytest.raises(ValueError):
        public_service_url(url)


def test_real_http_service_pins_metadata_and_preserves_rgb():
    import threading
    from sparx_agency.core.common.types.perception import Detection2D
    from sparx_agency.tasks.mapping.scene_graph.serve.detection_server import _ServerContext, _make_server

    class Detector:
        def detect(self, rgb):
            assert float(rgb[..., 0].mean()) > 240 and float(rgb[..., 2].mean()) < 15
            return [Detection2D(label="chair", score=0.9, bbox_xyxy=(1, 1, 6, 6), frame_w=8, frame_h=8)]

        def set_prompts(self, names):
            pass

    metadata = {"checkpoint_sha256": "synthetic", "detector_config": {"conf_thresh": 0.25}}
    server = _make_server(_ServerContext(Detector(), "test", "cpu", ["chair"], metadata), "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = HttpDetector("http://127.0.0.1:%d" % server.server_port, ["chair"])
    try:
        image = np.zeros((8, 8, 3), np.uint8)
        image[..., 0] = 255
        assert client.detect(image)[0].cls == "chair"
        assert client.health()["metadata"] == metadata
        client.session.post(client.url + "/set_classes", json={"classes": ["bed"]}).raise_for_status()
        with pytest.raises(ObjNavInternalError, match="vocabulary"):
            client.detect(image)
    finally:
        client.session.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_agent_navmesh_sets_habitat_031_navmesh_settings(monkeypatch):
    class FakeNavMeshSettings:
        def __init__(self):
            self.defaults_set = False
            self.agent_radius = None
            self.agent_height = None

        def set_defaults(self):
            self.defaults_set = True

    def fake_sim_module(has_navmesh_settings):
        class SimCfg:
            def __init__(self):
                if has_navmesh_settings:
                    self.navmesh_settings = None

        return SimpleNamespace(
            SimulatorConfiguration=SimCfg,
            NavMeshSettings=FakeNavMeshSettings,
            SensorType=SimpleNamespace(COLOR="color", DEPTH="depth", SEMANTIC="semantic"),
            CameraSensorSpec=SimpleNamespace,
            Configuration=lambda sim_cfg, agents: SimpleNamespace(sim_cfg=sim_cfg, agents=agents),
            agent=SimpleNamespace(
                AgentConfiguration=SimpleNamespace,
                ActionSpec=lambda name, actuation: (name, actuation),
                ActuationSpec=lambda amount: amount,
            ),
        )

    monkeypatch.setitem(sys.modules, "habitat_sim", fake_sim_module(has_navmesh_settings=True))
    agent_cfg = HabitatRGBDSimulator(camera(), actions(), 0.18, False, height_m=0.88, navmesh="agent")._configuration("scene.glb")
    assert agent_cfg.sim_cfg.navmesh_settings.defaults_set is True
    assert (agent_cfg.sim_cfg.navmesh_settings.agent_radius, agent_cfg.sim_cfg.navmesh_settings.agent_height) == (0.18, 0.88)

    pub_cfg = HabitatRGBDSimulator(camera(), actions(), 0.18, False, height_m=0.88, navmesh="published")._configuration("scene.glb")
    assert pub_cfg.sim_cfg.navmesh_settings is None

    monkeypatch.setitem(sys.modules, "habitat_sim", fake_sim_module(has_navmesh_settings=False))
    legacy_cfg = HabitatRGBDSimulator(camera(), actions(), 0.18, False, height_m=0.88, navmesh="agent")._configuration("scene.glb")
    assert not hasattr(legacy_cfg.sim_cfg, "navmesh_settings")

