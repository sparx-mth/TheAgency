"""Small RGB-D doubles plus a deterministic measured horizontal-sample stream."""
from dataclasses import replace

import numpy as np

from sparx_agency.core.planning.object_search.closing.ascent_observation import AscentPerception
from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan
from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.object_search.policy import RPTSearchPolicy
from sparx_agency.core.planning.object_search.settings import RPTSettings
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, FakeLLM, body_actions, episode, frame
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import BoxSegmenter
from sparx_agency.core.planning.objnav.agent.headless_agent import HeadlessObjNavAgent
from sparx_agency.core.planning.objnav.camera_geometry import project_to_image
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.core.planning.objnav.types.pose import AgentPose


class FakeRedNet:
    def __init__(self):
        self.calls = []

    def stairs(self, step, rgb, depth):
        self.calls.append(step)
        return np.zeros(depth.shape, bool)


def visual_agent(mode="active", limit=500, *, detector=None, visual=None, **kwargs):
    enabled = mode != "off"
    config = dict(map_size_m=24., segmentation=True, target_closing={"method": "ascent"},
                  frontier_lifecycle={"partition": "cognav_cc"}, allow_stair_traversal=mode == "active",
                  visual_multifloor=dict(mode=mode, **(visual or {})))
    config.update(kwargs)
    extra = dict(stair_segmenter=FakeRedNet(), stair_sam=BoxSegmenter(), visual_identity={"fake": True}) if enabled else {}
    p = RPTSearchPolicy(detector or FakeDetector("bed"), FakeLLM(), RPTSettings(**config), BoxSegmenter(), **extra)
    p.perception_type = AscentPerception
    ep = replace(episode(body_actions(True)), benchmark="mp3d", max_steps=limit)
    agent = HeadlessObjNavAgent(p, mp3d_label_mapper())
    agent.reset(ep)
    return p, ep, agent


def surface_stream(monkeypatch, p, sign):
    """Feed the actual rolling support graph, not a mocked arrival verdict."""
    x, y = np.meshgrid(np.arange(-40, 81), np.arange(-12, 13))
    x, y = (x.ravel() + .5) * .1, (y.ravel() + .5) * .1
    z = np.clip(np.floor(x / .25 + .5), 0, 15) * .18 * sign
    points = np.column_stack((x, y, z))

    def surfaces(obs):
        visible = points[abs(points[:, 0] - obs.pose.x) < 3.5]
        return visible, np.ones(len(visible), bool)
    monkeypatch.setattr(p.building.terrain, "_surfaces", surfaces)


def sample(ep, step, x, z=0., pitch=0., yaw=0., depth=.7):
    return frame(ep, step, depth, AgentPose(x, 0, z, yaw, pitch))


class FlightDetector:
    def __init__(self):
        self.visible = False
        self.mask = None
        self.target = False

    def detect(self, rgb):
        if self.target:
            return [Detection("chair", .95, (240., 170., 400., 310.))]
        if self.visible and self.mask.any():
            y, x = np.nonzero(self.mask)
            return [Detection("stairs", .95, (float(x.min()), float(y.min()), float(x.max()+1), float(y.max()+1)))]
        return []

    def stairs(self, step, rgb, depth):
        return self.mask

    def segment(self, rgb, boxes):
        return [self.mask for _ in boxes]


def floor_scene(monkeypatch, sign, **kwargs):
    """A small enclosed storey, a visible rim, and ideal RGB-D tread pixels only when facing the flight."""
    detector = FlightDetector()
    p, ep, agent = visual_agent(detector=detector, **kwargs)
    surface_stream(monkeypatch, p, sign)
    p.stair_segmenter = p.stair_sam = detector
    mapping = p.mapping.update
    level = Plan().wall(-10, -10, 10, 10).free(-3, -2., .2, 2.).world()
    def mapped(obs, **options):
        world = mapping(obs, **options)
        if not p.mapping.floor_id and options.get("integrate", True):
            p.mapping.worlds[0] = level
            return level
        return world
    monkeypatch.setattr(p.mapping, "update", mapped)
    x, y = np.meshgrid(np.arange(.16, 2.4, .02), np.arange(-.42, .42, .015))
    points = np.column_stack((x.ravel(), y.ravel(), np.floor(x.ravel() / .25 + .5) * .18 * sign))

    def capture(step, pose):
        obs = frame(ep, step, depth=.75, pose=pose)
        detector.mask = np.zeros(obs.depth_m.shape, bool)
        detector.visible |= p.visual_floors.state.phase == "INSPECT"
        if detector.visible and (pose.camera_pitch > 0) == (sign < 0):
            pixels, depth = project_to_image(points, ep.camera, pose)
            u, v = pixels.T
            valid = (depth > .5) & (depth < 5.) & (u >= 0) & (v >= 0) & (u < 640) & (v < 480)
            ij = v[valid].astype(int), u[valid].astype(int)
            detector.mask[ij] = True
            obs.depth_m[ij] = depth[valid]
        return obs
    return p, ep, agent, capture
