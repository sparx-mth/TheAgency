"""Small RGB-D doubles plus a deterministic measured horizontal-sample stream."""
from dataclasses import replace

import numpy as np

from sparx_agency.core.planning.object_search.closing.ascent_observation import AscentPerception
from sparx_agency.core.planning.object_search.policy import RPTSearchPolicy
from sparx_agency.core.planning.object_search.settings import RPTSettings
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, FakeLLM, body_actions, episode, frame
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import BoxSegmenter
from sparx_agency.core.planning.objnav.agent.headless_agent import HeadlessObjNavAgent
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
