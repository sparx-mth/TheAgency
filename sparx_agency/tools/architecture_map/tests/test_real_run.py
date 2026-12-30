"""The hand-written version maps, compared with real runs of the policy.

Every arrow between two blocks of our code must show up as a call between them,
and the blocks must come in the order the policy calls them.
"""
from __future__ import annotations

import re

import pytest

from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.tools.architecture_map.blocks import BLOCKS
from sparx_agency.tools.architecture_map.generate import MODEL_DIR
from sparx_agency.tools.architecture_map.tests.synthetic_run import ASCENT_CLOSES, run

VERSIONS = ("version_ascent", "version_ours", "version_ground_truth", "version_ground_truth_ascent")
#: Networks and annotations are stand-ins here, so nothing of these blocks runs.
NOT_RUN = {"ascent_models", "ground_truth"}
#: Data that ``policy.py`` carries from one block to the other, so neither calls the other.
CARRIED_BY_POLICY = {
    ("world_model", "frontiers"),         # the map, through FrontierSearch.refresh
    ("frontier_views", "route_planner"),  # the goal, through policy._navigate
    ("navigation", "agent"),              # the command plan() returns, here and in the next three
    ("closing", "agent"),
    ("exploration", "agent"),
    ("multifloor", "agent"),              # the made-up home has no stairs, so this one is not exercised
    ("ascent", "perception"),             # the boxes and masks the closing reads
}
#: The blocks that look at every picture, whoever then owns the move.
OBSERVERS = ("frame_log", "ascent", "perception", "multifloor", "closing", "world_model", "frontier_views")


def _arrows(version):
    text = (MODEL_DIR / "versions.c4").read_text(encoding="utf-8")
    body = text.split("dynamic view %s {" % version)[1].split("\n  }\n")[0]
    return re.findall(r"^\s+(\w+) -\[flow\]-> (\w+)", body, re.M)


@pytest.fixture(scope="module", params=VERSIONS)
def runs(request):
    version = request.param
    return version, run(version, chair=True, max_steps=120), run(version, chair=False, max_steps=180)


def test_the_made_up_home_exercises_each_version(runs):
    version, (_, actions, phases), (_, search_actions, _) = runs
    assert actions[-1] == DiscreteAction.STOP and phases[-1] == "STOP"
    assert DiscreteAction.STOP not in search_actions
    if version not in ASCENT_CLOSES:
        assert {"BEARING", "VERIFY", "CLOSE"} <= set(phases)


def test_every_arrow_is_a_call_in_a_real_run(runs):
    version, (with_chair, _, _), (without, _, _) = runs
    called = {frozenset(pair) for recorder in (with_chair, without) for pair in recorder.calls}
    drawn = {(a, b) for a, b in _arrows(version) if {a, b} <= set(BLOCKS) - NOT_RUN}
    assert drawn
    assert {pair for pair in drawn if frozenset(pair) not in called} <= CARRIED_BY_POLICY


def test_the_steps_are_in_the_order_the_policy_takes_them(runs):
    version, (recorder, _, _), _ = runs
    drawn = [block for block in dict.fromkeys(target for _, target in _arrows(version)) if block in OBSERVERS]
    for called in recorder.steps:
        real = [block for block in called if block in drawn]
        assert real == [block for block in drawn if block in real]
