"""The offline survey of frontier partitions: what it counts, on a recording whose every boundary is drawn by hand.

The synthetic recording of ``test_frontier_view_replay.py`` -- an agent
turning in place in a 5 x 4 m room -- has two boundaries from the start (a
stub of floor through a north opening, and the floor beside a cell-deep
strip of unknown along the south wall) and a third from action 6 (a
corridor through an east doorway). Each is under a view wide and stands
apart from the others, so every rule draws the same three and the survey's
numbers can be worked out from the plan.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from sparx_agency.core.planning.exploration.frontier_partitions import LOCAL, PARTITIONS
from sparx_agency.core.planning.exploration.frontier_ranking import accessible_frontiers
from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan, VALUES, pose
from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_partition_measures as measures
from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_partition_survey as survey_tool
from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_view_replay as replay_tool
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_frontier_view_replay import STEPS, write_run

RULES = ("baseline",) + LOCAL


@pytest.fixture(scope="module")
def surveyed(tmp_path_factory):
    recording, _ = write_run(tmp_path_factory.mktemp("partition_survey"))
    return recording, survey_tool.survey([recording], RULES, every=1)


def test_every_rule_is_measured_on_the_same_decisions_and_draws_the_three_boundaries(surveyed):
    _, result = surveyed
    assert result["partitions"] == list(RULES) and result["every"] == 1
    for name in result["partitions"]:
        maps = result["maps"][name]
        # Two boundaries for six actions, three for the last five.
        assert maps["decisions"] == STEPS == 11
        assert maps["clusters_per_decision"] == pytest.approx((6 * 2 + 5 * 3) / 11, abs=0.005)
        # Nothing the frontier holds is left out, and no boundary is wider than a view or far from its goal.
        assert maps["assigned"] == 1.0 and maps["over_view"] == 0.0 == maps["over_visit"] and maps["far"] == 0.0
        assert maps["left_out"] == 0.0 == maps["unreached"] == maps["stranded"] == maps["under_node_floor"]
        assert maps["per_100_cells"] == pytest.approx(100 * 27 / 664, abs=0.005)
        # The three lie metres apart: none looks into another's unknown.
        assert maps["redundant"] == 0.0
        assert maps["kernel_ms_p50"] > 0.0
        tally = result["tallies"][name]
        # The stub's boundary is 22 cells and the strip's 22; the corridor's grows from 24 to 54 on action 9.
        assert tally["frontier_cells"] == tally["assigned_cells"] == 11 * 44 + 3 * 24 + 2 * 54
        assert sum(tally["reach_bins"]) == tally["assigned_cells"] and sum(tally["span_bins"]) == tally["clusters"] == 27


def test_the_route_is_replayed_through_the_methods_own_registry_and_ledger(surveyed):
    _, result = surveyed
    for name in result["partitions"]:
        route = result["route"][name]
        # Anchored ids: the corridor's node is retired when the corridor is mapped further on action 9, and
        # what replaces it is a new id -- four in all, 2.5 a decision.
        assert (route["episodes"], route["actions"], route["ids"]) == (1, STEPS, 4)
        assert route["ids_per_100_actions"] == pytest.approx(400 / 11, abs=0.01)
        assert route["nodes_per_action"] == pytest.approx(27 / 11, abs=0.001)
        # The stub and the strip are scored once each. The doorway opens behind the agent, and only frames
        # taken since a boundary appeared may show it: neither its node nor its successor is ever asked about.
        assert route["calls"] == 2 and route["scored_share"] == 0.5
        assert route["gone_soon"] == 0.0 and route["repeats"] == 0.0
    maps_only = survey_tool.survey([surveyed[0]], ("opening_visit",), every=4, route=False)
    assert maps_only["route"] is None and maps_only["maps"]["opening_visit"]["decisions"] == 3   # actions 0, 4, 8
    assert "opening_visit" in survey_tool.report(result) and "Along the route" in survey_tool.report(result)
    assert "Along the route" not in survey_tool.report(maps_only)
    assert "every recorded action" in survey_tool.report(result) and "every 4th" in survey_tool.report(maps_only)


def test_the_baseline_is_measured_on_its_nodes_and_every_other_rule_on_its_clusters():
    # A room whose east wall has two doorways half a metre wide, 0.4 m of wall between them.
    plan = Plan().wall(-0.1, -1.6, 3.1, 1.6).free(0.0, -1.5, 3.0, 1.5)
    plan.free(3.0, 0.2, 3.1, 0.7).free(3.0, -0.7, 3.1, -0.2)
    world = plan.world()
    cost = np.where(world.grid == VALUES.free, 1.0, np.inf)
    asked = {}
    for name in ("baseline", "cognav_cc") + LOCAL:
        inventory = accessible_frontiers(world, cost, None, (1.05, 0.05), 0.0, partition=name)
        assert len(inventory.clusters) == 2 and all(cluster.size == 5 for cluster in inventory.clusters)
        asked[name] = measures.questions(world, inventory, name)
    # The baseline merges clusters within 1.5 m of the longest into one node: one question, ten cells.
    assert [rows.size for rows, _, _ in asked["baseline"]] == [10]
    # A wall stands between the two doorways: the rules that reach the registry unmerged ask about each.
    for name in ("cognav_cc",) + LOCAL:
        assert [rows.size for rows, _, _ in asked[name]] == [5, 5]


def decision(plan, name, here=(0.05, 0.05), impassable=None):
    """The tally of one decision on a drawn plan: nothing settled, every free cell passable but for ``impassable``."""
    world = plan.world()
    cost = np.where(world.grid == VALUES.free, 1.0, np.inf)
    if impassable is not None:
        cost[plan.cells(*impassable)] = np.inf
    inputs = replay_tool.PlanningInputs(world, np.zeros(world.grid.shape, dtype=bool), None, world, cost, cost)
    tally = measures.new_tally()
    measures.tally_decision(tally, name, inputs, pose(*here), measures.reachable_frontier(inputs, pose(*here)))
    return tally


def test_frontier_that_is_not_asked_about_is_accounted_for():
    # A room 4.8 m wide with its north side unseen: 48 cells of straight boundary, one visit wide.
    room = Plan().wall(-2.5, -2.1, 2.5, 2.0).free(-2.4, -2.0, 2.4, 2.0)
    counts = lambda tally: tuple(tally[key] for key in ("frontier_cells", "grouped_cells", "assigned_cells",
                                                         "stranded_cells", "unreached_cells"))
    assert counts(decision(room, "opening_visit")) == (48, 48, 48, 0, 0)
    # Floor the planner cannot stand on under the middle 2.4 m of it. One cluster stands on one cell, the cell
    # nearest its middle; with no passable cell within 0.8 m of that the whole boundary is dropped, though the
    # planner reaches both of its ends: stranded.
    middle = (-1.2, 0.8, 1.2, 2.0)
    assert counts(decision(room, "opening_visit", impassable=middle)) == (48, 48, 0, 48, 0)
    # Cut to a view it is two clusters, each standing near an end of the blocked stretch: nothing is lost.
    halves = decision(room, "opening_view", impassable=middle)
    assert counts(halves) == (48, 48, 48, 0, 0) and halves["clusters"] == 2
    # With all of it out of the planner's reach no rule can ask about it: unreached, and no rule's doing.
    for name in ("opening_visit", "opening_view", "baseline"):
        assert counts(decision(room, name, impassable=(-2.4, 0.8, 2.4, 2.0))) == (48, 48, 0, 0, 48)
    summary = measures.summarise_maps(decision(room, "opening_visit", impassable=middle))
    assert (summary["assigned"], summary["stranded"], summary["unreached"], summary["left_out"]) == (0.0, 1.0, 0.0, 0.0)
    assert summary["under_node_floor"] == 0.0 and summary["per_100_cells"] is None


def test_redundancy_reads_zero_along_a_wall_and_two_round_an_island():
    # Four metres of straight boundary: two views that look the same way, past each other. A measure that grew
    # the unknown behind each every way would overlap them at the cut and call both redundant.
    wall = Plan().wall(-1.1, -2.1, 5., 2.1).free(-1., -2., 5., 2.)
    cut = decision(wall, "opening_view")
    assert (cut["clusters"], cut["redundant_clusters"], cut["over_view"]) == (2, 0, 0)
    whole = decision(wall, "opening_visit")
    assert (whole["clusters"], whole["redundant_clusters"], whole["over_view"], whole["over_visit"]) == (1, 0, 1, 0)
    # An island of unknown a metre wide and four long in the middle of a room. Cut to a view it is asked about
    # from both ends, and each end looks down the whole of it: two questions about one space.
    island = Plan().wall(-3.1, -4.1, 3.1, 4.1).free(-3., -4., 3., 4.).unknown(1., -2., 2., 2.)
    ends = decision(island, "opening_view")
    assert (ends["clusters"], ends["redundant_clusters"]) == (2, 2)
    one = decision(island, "opening_visit")
    assert (one["clusters"], one["redundant_clusters"]) == (1, 0)
    # What a group looks into is read along its cells' facing, to the first known cell.
    unknown = np.zeros((12, 12), dtype=bool)
    unknown[2:8, 3:9] = True
    rows, cols = np.full(6, 8), np.arange(3, 9)                 # the floor under the block looks up into it
    facing = np.tile((0.0, -1.0), (6, 1))
    region = measures.looked_into(unknown, rows, cols, facing, depth=4)
    assert sorted(region.tolist()) == [r * 12 + c for r in range(4, 8) for c in range(3, 9)]
    assert measures.looked_into(unknown, rows, cols, np.zeros((6, 2)), depth=4).size == 0   # no facing, no look


def test_a_box_already_shown_in_the_same_picture_is_a_repeated_question():
    def event(step, node, frame, window):
        view = SimpleNamespace(name=frame, window=window)
        return SimpleNamespace(step=step, node=SimpleNamespace(node_id=node), views=SimpleNamespace(views=(view,)))

    assert measures._overlap((0, 0, 9, 9), (0, 0, 9, 9)) == 1.0
    assert measures._overlap((0, 0, 9, 9), (10, 0, 19, 9)) == 0.0
    assert measures._overlap((0, 0, 9, 9), (5, 0, 14, 9)) == pytest.approx(50 / 150)
    events = [event(3, 1, "step_000003.jpg", (100, 200, 140, 300)),
              event(3, 2, "step_000003.jpg", (104, 200, 144, 300)),     # the same doorway, four pixels over
              event(5, 3, "step_000003.jpg", (400, 200, 440, 300)),     # the same picture, another doorway
              event(7, 4, "step_000007.jpg", (100, 200, 140, 300))]     # the same box in another picture
    assert measures.repeated_questions(events) == 1
    assert measures.repeated_questions(list(reversed(events))) == 1 and measures.repeated_questions([]) == 0


def test_a_sample_is_named_by_a_root_and_a_number(tmp_path):
    for scene, keys in (("b-scene", ("k3", "k1", "k2")), ("a-scene", ("k9",))):
        for key in keys:
            (tmp_path / "arm" / scene / "recordings" / key).mkdir(parents=True)
            (tmp_path / "arm" / scene / "recordings" / key / "map_journal.npz").write_bytes(b"")
    (tmp_path / "arm" / "a-scene" / "recordings" / "no-journal").mkdir()
    chosen = survey_tool.sample_recordings(tmp_path, per_scene=2)
    assert [str(path.relative_to(tmp_path / "arm")) for path in chosen] == [
        "a-scene/recordings/k9", "b-scene/recordings/k1", "b-scene/recordings/k2"]
    with pytest.raises(ValueError, match="unknown frontier partition"):
        survey_tool.survey(chosen, ("made-up",))
    assert set(survey_tool.build_parser().parse_args(["x"]).partitions) == set(PARTITIONS)




