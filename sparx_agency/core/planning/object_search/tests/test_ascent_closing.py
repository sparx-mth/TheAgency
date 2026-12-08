from dataclasses import replace
import math
from unittest.mock import patch

import numpy as np
import pytest

from sparx_agency.core.mapping.objects.ascent_cloud import AscentCloud
from sparx_agency.core.planning.object_search.closing.ascent_observation import add_mask, at_image_edge
from sparx_agency.core.planning.object_search.frontier_views.scoring import WIRE_CODEC
from sparx_agency.core.planning.object_search.frontier_views.search import FrontierSearch
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, FakeLLM
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import at, pigeon_policy
from sparx_agency.core.planning.objnav.types.pose import AgentPose


class Score(FakeLLM):
    def __init__(self, *values):
        super().__init__()
        self.values = iter(values)
        self.checks = []
        self.images = []

    def chat_json(self, system, user, **kwargs):
        if user.startswith("Seems like there is a "):
            assert tuple(kwargs) == ("image_jpeg",) and kwargs["image_jpeg"]
            self.checks.append(user)
            self.images.append(kwargs["image_jpeg"])
            return {"probability": next(self.values)}
        return super().chat_json(system, user, **kwargs)


def build(*scores, category="chair", confidence=0.8):
    vlm = Score(*scores)
    det = FakeDetector(category, confidence)
    policy, ep = pigeon_policy(llm=vlm, detector=det, category=category, method="ascent")
    policy.plan(at(ep, 0))
    assert not policy.closing.active and not policy.closing.cloud.marked, "first frame initializes the floor"
    return policy, ep, det, vlm


@pytest.mark.parametrize("x,need_stall", [(1.48, False), (1.18, True)])
def test_stop_requires_latched_check_not_a_terminal_frame_detection(x, need_stall):
    p, ep, det, vlm = build(0.1499, 0.15)
    obs = at(ep, 1)
    obs = replace(obs, rgb=np.full_like(obs.rgb, 203))
    first = p.plan(obs)
    assert first.waypoints and first.info["closing_method"] == "ascent" and not vlm.checks
    assert not p.plan(at(ep, 2, x=0.1)).stop and not p.closing.locked
    assert vlm.images == [WIRE_CODEC.encode(obs.rgb)]
    assert not p.plan(at(ep, 3, x=0.2)).stop and p.closing.locked
    assert not p.plan(at(ep, 4, x=0.3)).stop  # still visible; no more VLM requests
    det.confidence = 0.1
    near = p.plan(at(ep, 5, x=x))
    if need_stall:
        assert not near.stop and 0.6 < near.info["range_m"] < 1
        near = p.plan(at(ep, 6, x=x + 0.02))  # less than 10 cm of progress
    assert near.stop and near.info["kind"] == "target_stop"
    assert vlm.checks == ["Seems like there is a chair ahead."] * 2
    assert p.closing.diagnostics()["verifier_calls"] == 2


def test_unverified_arrival_resumes_frontiers_on_that_action_and_cannot_reacquire_disabled_cells():
    p, ep, det, _ = build(0.14)
    p.plan(at(ep, 1))
    p.plan(at(ep, 2, x=0.2))
    det.confidence = 0
    frontiers = p.frontiers
    assert isinstance(frontiers, FrontierSearch)
    with patch.object(frontiers, "plan", wraps=frontiers.plan) as search:
        arrived = p.plan(at(ep, 3, x=1.5))
        assert search.called and p._action_owner != "target_closing" and arrived.info.get("kind") != "target_stop"
    assert not p.closing.active and p.closing.last_release == "unverified"
    assert p.closing.cloud.disabled and not p.closing.cloud.trusted
    det.confidence = 0.8
    p.plan(at(ep, 4))
    assert not p.closing.active and not p.closing.verifier.confirmed


def test_exactly_one_hundred_approach_steps_even_if_frames_are_unanswered():
    p, ep, det, _ = build()
    obs = at(ep, 1)
    p.plan(obs)
    p.closing.note_blocked()
    assert p.closing.walk.blocked == 1
    for i in range(2, 100):
        p.closing.observe(replace(obs, step=i))  # no perception response for this step
        p.closing.observe(replace(obs, step=i))  # duplicate callback does not spend the budget
    assert p.closing.active and p.closing.steps == 99
    det.confidence = 0
    p.plan(replace(obs, step=100))
    assert not p.closing.active and p.closing.last_release == "timeouts" and p.closing.cloud.disabled
    assert p.closing.diagnostics()["counts"]["blind_frames"] == 98
    p.reset(ep, p.target)
    assert not p.closing.cloud.disabled and p.closing.verifier.calls == 0


def test_no_depth_no_cloud_and_no_low_confidence_takeover():
    p, ep, det, _ = build(confidence=0.7999)
    p.plan(at(ep, 1))
    assert not p.closing.active
    det.confidence = 0.8
    obs = at(ep, 2)
    p.plan(replace(obs, depth_m=np.full_like(obs.depth_m, np.inf)))
    assert not p.closing.active and not p.closing.cloud.marked


def test_each_mask_uses_only_its_largest_cluster_and_camera_pose_not_global_distance():
    _, ep, _, _ = build()
    obs = replace(at(ep, 0), pose=AgentPose(8, -4, 0.5, math.pi / 2))
    depth = np.full_like(obs.depth_m, np.inf)
    depth[180:270, 270:370] = 2
    depth[30:57, 300:327] = 3.8
    obs = replace(obs, depth_m=depth)
    cloud = AscentCloud()
    add_mask(cloud, obs, np.isfinite(depth), np.random.default_rng(42))
    assert len(cloud.trusted) == 1 and not cloud.provisional
    pts = cloud.trusted[0]
    assert 100 <= len(pts) <= 5000 and np.allclose(pts[:, 1], -2)
    assert np.abs(pts[:, 0] - 8).max() < 0.4


def test_far_optical_depth_and_horizontal_edge_are_provisional_not_discarded():
    _, ep, _, _ = build()
    obs = at(ep, 0)
    mask = np.zeros(obs.rgb.shape[:2], dtype=bool)
    mask[:90, 260:360] = True
    assert not at_image_edge(mask), "top edge alone does not count"
    mask[:] = False
    mask[180:280, :90] = True
    assert at_image_edge(mask)
    cloud = AscentCloud()
    assert add_mask(cloud, obs, mask, np.random.default_rng(0))
    assert len(cloud.provisional) == 1 and not cloud.trusted
    mask[:] = False
    mask[180:280, 270:370] = True
    far = replace(obs, depth_m=np.full_like(obs.depth_m, obs.camera.max_depth_m * 0.98))
    assert add_mask(cloud, far, mask, np.random.default_rng(0))
    assert len(cloud.provisional) == 2 and not cloud.trusted
