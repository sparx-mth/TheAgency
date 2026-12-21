"""Observed adjacency, one exception, and abstention for ambiguous ranks."""
from dataclasses import replace

import numpy as np
import pytest

from sparx_agency.core.localization.floor_atlas import FloorConnection
from sparx_agency.core.planning.object_search.multifloor.floor_history import FloorHistory
from sparx_agency.core.planning.object_search.multifloor.floor_priors import (
    AscentPriors, NoPriors, category_key, embeddings, floor_multiplier, room_multiplier)
from sparx_agency.core.planning.object_search.multifloor.records import (
    EpisodeState, FrameTag, FrontierBid, Portal, Transition)
from sparx_agency.core.planning.object_search.multifloor.settings import VisualMultiFloorSettings


@pytest.mark.parametrize("sign", [-1, 1])
def test_parallel_reversal_never_qualifies_and_no_fourth_storey(sign):
    state = EpisodeState(500)
    h = FloorHistory(state, VisualMultiFloorSettings(mode="active", allow_return=True))
    h.bind(7, 0., 0)
    p = Portal(0, 7, sign, 0., (0., 0.))
    assert h.permits_new(p) and h.permits_new(replace(p, direction=-sign))
    for i, destination in enumerate((3, 9)):
        assert h.permits_new(p)
        tx = Transition("new", p.floor_id, 0., p.id, sign, None, 1, 2, "HANDOFF", 3, destination_id=destination)
        h.arrive(tx, FloorConnection(i, p.floor_id, destination, []), sign * (i+1) * 2.7, 4, None, None)
        reverse = Portal(10, destination, -sign, 0., (1., 0.))
        assert not h.permits_new(reverse) and not h.permits_return(reverse)
        edge = replace(reverse, destination=p.floor_id, edge_id=i)
        assert h.permits_return(edge) and not h.permits_return(replace(edge, edge_id=99))
        p = replace(p, floor_id=destination)
    assert state.confirmed_count == 3 and state.new_switches == 2 and not h.permits_new(p)
    state.returns_used += 1
    assert not h.permits_return(edge) and not h.permits_new(p)


def test_only_unanimous_rank_gets_a_floor_factor():
    poses = embeddings(99, {99: 2.7}, [], [], 1)
    rows = {2: (.4, .6), 3: (.1, .2, .7)}
    assert len(poses) == 3 and floor_multiplier(rows, poses)[0] == 1.
    assert floor_multiplier(rows, embeddings(99, {99: 2.7}, [], [], 1, counts=(2,)))[0] == pytest.approx(1.1)
    ranks = embeddings(8, {8: 0., 4: -2.7}, [(4, 8, 1, 0)], [(8, 1, None), (8, 1, None)], 1)
    assert ranks == {(3, 2, 3)} and floor_multiplier(rows, ranks)[0] == pytest.approx(1.25)
    assert not embeddings(8, {8: 0., 4: -2.7}, [(4, 8, -1, 0)], [], 1)
    assert floor_multiplier({}, ranks)[0] == 1.


def test_room_evidence_is_optional_cached_lossless_and_visit_scoped():
    assert NoPriors().room(None) == NoPriors().floor(None, None, None) == 1.
    assert category_key("tv_monitor") == "tv" and category_key("sofa") == "couch"
    assert room_multiplier({"office": 1.}, ("hall", "other"), {})[0] == .95
    assert room_multiplier({}, ("unsupported",), {})[0] == 1.
    class Classifier:
        calls = 0

        def classify_scene(self, step, rgb, depth):
            self.calls += 1
            assert step == 7 and np.all(rgb == 12) and np.all(depth == .25)
            return ("unknown", "mapped", "office", "bedroom", "garage")
    model = Classifier()
    prior = AscentPriors({"room": {"sofa": {"office": .9}}, "mapping": {"mapped": "office"}}, "couch", model)
    bid = FrontierBid(0, 1, (1, 1), (0., 0.), (0., 0.), frozenset(), frame_names=("a", "b"))
    for step, name, kind in ((7, "a", "stable"), (9, "b", "flight")):
        prior.remember(FrameTag(step, name, 0, 0, kind, kind == "stable", True), np.full((2, 3, 3), 12, np.uint8),
                       np.full((2, 3), .25, np.float32))
    assert prior.room(bid) == prior.room(bid) == 1.25 and model.calls == 1
