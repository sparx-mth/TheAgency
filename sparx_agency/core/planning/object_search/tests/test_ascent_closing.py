from dataclasses import replace
import math
from unittest.mock import patch

import numpy as np
import pytest

from sparx_agency.core.mapping.objects.ascent_cloud import AscentCloud
from sparx_agency.core.planning.object_search.closing.ascent_observation import add_mask, at_image_edge
from sparx_agency.core.planning.object_search.closing.ascent_verifier import candidate_view
from sparx_agency.core.planning.object_search.frontier_views.search import FrontierSearch
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, FakeLLM
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import at, pigeon_policy
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A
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
    det = FakeDetector(category, 0.)
    policy, ep = pigeon_policy(llm=vlm, detector=det, category=category, method="ascent")
    policy.plan(at(ep, 0))
    assert not policy.closing.active and not policy.closing.bank.tracks, "first frame initializes the floor"
    det.confidence = confidence
    return policy, ep, det, vlm


def test_only_box_on_initialization_frame_can_be_verified_next_step():
    vlm, det = Score(.8), FakeDetector('chair', .8)
    p, ep = pigeon_policy(llm=vlm, detector=det, method='ascent')
    p.plan(at(ep, 0))
    assert not p.closing.active and len(p.closing.bank.tracks) == 1
    det.confidence = 0.
    p.plan(at(ep, 1))
    assert p.closing.locked and p.closing.trace['verification']['capture_step'] == 0


@pytest.mark.parametrize("action", [A.TURN_LEFT, A.TURN_RIGHT, A.LOOK_UP, A.LOOK_DOWN, None, A.MOVE_FORWARD])
def test_stored_crop_and_actual_forward_receipt_in_near_band(action):
    p, ep, det, vlm = build(0.15)
    obs = at(ep, 1)
    obs = replace(obs, rgb=np.full_like(obs.rgb, 203))
    first = p.plan(obs)
    assert first.waypoints and first.info["closing_method"] == "ascent" and not vlm.checks
    det.confidence = 0.1
    near_obs = at(ep, 2, x=1.18)
    # Isolate STOP from pathfinding; the converter may actually emit a turn or pitch correction.
    with patch.object(p.closing.walk, "to_target", return_value=first):
        near = p.plan(near_obs)
        assert not near.stop and .6 < near.info["range_m"] < 1 and p.closing.locked
        assert p.closing.trace["verification"]["stored"]
        assert vlm.images == [candidate_view(obs.rgb, (280, 200, 360, 280))]
        if action is not None:
            p.notify_action(near_obs, action)
        near = p.plan(at(ep, 3, x=1.18))
        assert near.stop == (action == A.MOVE_FORWARD)
        if near.stop:
            assert near.info["gate"] == "forward_stall"
        else:
            p.notify_action(at(ep, 3, x=1.18), A.TURN_RIGHT)
            close = p.plan(at(ep, 4, x=1.5))
            assert close.stop and close.info["gate"] == "close_range"  # never ban STOP after turns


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
    assert p.closing.diagnostics()["disabled_cells"] and not p.closing.diagnostics()["marked_cells"]
    det.confidence = 0.8
    p.plan(at(ep, 4))
    assert not p.closing.active and not p.closing.locked and p.closing.track is None


def test_gap_expires_track_instead_of_spending_100_blind_actions():
    p, ep, det, _ = build(.95, .01)
    obs = at(ep, 1)
    p.plan(obs)
    p.closing.note_blocked()
    assert p.closing.walk.blocked == 1
    for i in range(2, 9):
        p.closing.observe(replace(obs, step=i))  # no perception response for this step
        p.closing.observe(replace(obs, step=i))  # duplicate callback does not spend the budget
    assert not p.closing.active and p.closing.last_release == "sighting_gap"
    assert p.closing.diagnostics()["counts"]["blind_frames"] == 7
    p.plan(at(ep, 9))
    p.plan(at(ep, 10))
    assert p.closing.track.id == 2 and not p.closing.locked
    p.reset(ep, p.target)
    assert not p.closing.banks and p.closing.verifier.calls == 0


def test_no_depth_no_cloud_and_no_low_confidence_takeover():
    p, ep, det, _ = build(confidence=0.7999)
    p.plan(at(ep, 1))
    assert not p.closing.active
    det.confidence = 0.8
    obs = at(ep, 2)
    command = p.plan(replace(obs, depth_m=np.full_like(obs.depth_m, np.inf)))
    assert not command.stop and command.info["kind"] == "target_box_relook"
    assert not p.closing.bank.tracks and p.closing.trace["boxes"][0]["drop"] == "depth"
    p.plan(replace(obs, step=3, depth_m=np.full_like(obs.depth_m, np.inf)))
    assert not p.closing.active and p.closing.trace["relook"] == "cooldown"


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
