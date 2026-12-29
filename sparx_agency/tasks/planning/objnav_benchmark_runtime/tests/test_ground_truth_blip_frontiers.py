"""``--perception ground-truth --frontier-scorer blip2``: GT boxes and masks, frontiers valued by BLIP-2 ITC.

No network: the ASCENT host's ``/health`` and similarity routes are replaced by a fake ``requests``.
"""
from __future__ import annotations

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.frontier_views.scoring import ask_frontier
from sparx_agency.core.planning.object_search.policy import RPTSearchPolicy
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.perception import GroundTruthDetector
from sparx_agency.tasks.planning.objnav_benchmark_runtime.policy_factory import build_policy
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services import blip2_frontier
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.blip2_frontier import Blip2FrontierClient
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ground_truth_perception import (
    MAPPER, arguments, source_with)

URL = "http://127.0.0.1:18093"
BLIP2 = {"match_head": "itc", "weights": {"blip2_pretrained.pth": "f31f"}, "device": "cuda:0"}


class Response:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


class FakeHost:
    """An ASCENT model host; ``route`` is None for a build that predates ``/frontier_itc``."""

    def __init__(self, route="/frontier_itc", score=0.31):
        self.route, self.score, self.posts = route, score, []

    def get(self, url, timeout):
        assert url == URL + "/health"
        return Response(dict(blip2=BLIP2, **({"frontier_route": self.route} if self.route else {})))

    def post(self, url, json, timeout):
        self.posts.append((url, json["txt"], json["method"]))
        return Response({"response": self.score})


@pytest.fixture
def host(monkeypatch):
    fake = FakeHost()
    monkeypatch.setattr(blip2_frontier, "requests", fake)
    return fake


def blip_arguments(**overrides):
    return arguments(**dict(dict(agent="rpt", frontier_scorer="blip2", frontier_blip_url=URL), **overrides))


def test_the_factory_pairs_ground_truth_perception_with_the_blip2_frontier_scorer(host):
    policy, method = build_policy(blip_arguments(), MAPPER, defaults={"body_height_m": 0.88, "body_radius_m": 0.18},
                                  ground_truth=source_with({2: "chair"}))
    assert isinstance(policy, RPTSearchPolicy) and isinstance(policy.detector, GroundTruthDetector)
    assert isinstance(policy.vlm_client, Blip2FrontierClient) and policy.ascent is None
    assert method["publishable"] is False and method["frontier_scorer"] == "blip2"
    assert method["llm"] == {"backend": "blip2", "model": blip2_frontier.FRONTIER_MODEL, "base_url": URL}
    assert method["frontier_search"]["prompt"] == blip2_frontier.FRONTIER_PROMPT_VERSION
    assert method["llm_identity"]["weights"] == BLIP2["weights"]


def test_a_frontier_sheet_is_scored_with_the_ascent_caption_and_clipped(host):
    client = Blip2FrontierClient(URL)
    host.score = 1.7
    assert ask_frontier(client, "chair", [np.zeros((8, 8, 3), np.uint8)]) == 1.0
    assert host.posts == [(URL + "/frontier_itc", "Seems like there is a chair ahead.", "cosine")]


def test_a_host_built_before_frontier_itc_is_asked_on_its_identical_blip2itm_route(monkeypatch):
    fake = FakeHost(route=None)
    monkeypatch.setattr(blip2_frontier, "requests", fake)
    Blip2FrontierClient(URL).score_frontier("sofa", np.zeros((8, 8, 3), np.uint8))
    assert fake.posts[0][0] == URL + blip2_frontier.LEGACY_ROUTE


@pytest.mark.parametrize("overrides, message", [
    (dict(perception="service"), "ground-truth"),
    (dict(frontier_blip_url=None), "go together"),
])
def test_the_blip2_scorer_is_refused_outside_ground_truth_or_without_its_host(host, overrides, message):
    with pytest.raises(ValueError, match=message):
        build_policy(blip_arguments(**overrides), MAPPER, ground_truth=None if "perception" in overrides
                     else source_with({2: "chair"}))
