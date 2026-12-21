"""Replay a recording through the frontier-view selector, offline: which past frames would each frontier node have been shown with?

Before any model is asked what lies behind a frontier, the question that
can be answered from a recording alone is whether the pictures to ask it
with exist. A recording holds the map of every action (``map_journal.npz``)
and the pose of every action (``steps.jsonl``); a frame log
(``OBJNAV_FRAME_LOG_DIR``) holds every frame under its capture pose. This
module walks the episode again, action by action, with no simulator, no
policy and no model:

1. the map of the action is read from the journal, and the frontier
   inventory rebuilt on it by the method's own code -- the planner the
   settings configure (``RPTSettings.planner_params``), the cost grids the
   policy reads, ``accessible_frontiers`` over the settled unknown
   (:func:`inventory_at`);
2. the inventory's clusters become **frontier nodes** with sticky ids
   (``core/planning/object_search/frontier_views/nodes.py``);
3. every node not yet scored is offered the frames logged so far, and the
   selector (``frontier_views/selection.py``) chooses its one to three views
   or says why it has none;
4. the score-once rule (``frontier_views/score_ledger.py``) scores a node
   the first action it has a usable view, never again, and marks one that
   is still there after the agent stood at it as blocked.

Steps 3 and 4 run once per **variant** over the same nodes, so one pass
compares what is being proposed against what it replaces:

* ``selected`` -- the selector as configured;
* ``through_only`` -- the strict reading of Strategy B (``at_weight`` 0):
  only a frame that looks past the boundary counts;
* ``current_frame`` -- no memory at all: only the frame of the action
  itself, which is what a model could be shown without a frame log.

Beside this module: ``frontier_view_frames`` finds the episode's frames,
``frontier_view_hindsight`` measures afterwards what the chosen frames
showed of the space mapped later, ``frontier_view_metrics`` turns the walk
into numbers, ``frontier_view_sheets`` into pictures to look at.

Usage::

    python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_view_replay <recording dir> [...]
        [--frames <frame log root>] [--camera hm3d|mp3d] [--json out.json] [--sheets <dir>] [--max-sheets N]
        [--at-weight W] [--max-range M] [--max-frames N] [--corner-slack N] [--min-cells N] [--min-age N]
        [--no-hindsight] [-v]

Without ``--frames`` the frames are taken to be one per recorded action at
the recorded pose -- which is what a frame log holds -- so every recording
with a map journal can be replayed; the contact sheets need the images.

**How faithful the rebuilt inventory is, is measured.** The journal holds
the map each decision planned on (the policy stores the world with seen
staircases and drops masked back as the storey's map before the recording
reads it), and the recording lists the frontier goals of the inventory the
policy last built, with the action it built it on. Wherever that action is
the replayed one, the rebuilt goals are compared with the recorded ones
(:func:`same_as_recorded`) and the report says on how many actions they
were the same.

**What the replay does not reproduce.** The nodes are those of the route
the recorded policy walked: a policy that orders its visits differently
sees other frontiers.

Reads only; writes nothing into the recording. Python 3.9 syntax.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from sparx_agency.core.planning.environment import OccupancyGrid2D, OccupancyGrid2DParams
from sparx_agency.core.planning.exploration.frontier_ranking import FrontierInventory, accessible_frontiers
from sparx_agency.core.planning.object_search.frame_log.interfaces import FrameRecord
from sparx_agency.core.planning.object_search.frontier_views.nodes import FrontierNode, NodeSettings, frontier_nodes
from sparx_agency.core.planning.object_search.frontier_views.registry import AnchoredRegistry
from sparx_agency.core.planning.object_search.frontier_views.score_ledger import ScoreLedger
from sparx_agency.core.planning.object_search.frontier_views.selection import NodeViews, challenger, initial_views, pose_key, select_views
from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings, ViewSettings
from sparx_agency.core.planning.objnav.action_converter import ActionConverterParams
from sparx_agency.core.planning.object_search.settings import RPTSettings
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.core.planning.planners.astar.cost_grid_2d import assemble_cost_grid
from sparx_agency.core.planning.planners.astar.weighted_planner_2d import WeightedAStarPlanner2D
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_view_frames import EpisodeFrames, load_frames, pose_of
from sparx_agency.tasks.planning.objnav_benchmark_runtime.floor_panels import replay_journal
from sparx_agency.tasks.planning.objnav_benchmark_runtime.review_recording import MapAtStep, load_json
from sparx_agency.tasks.planning.objnav_benchmark_runtime.room_extent_replay import VALUES, load_rows

#: Which frames a variant may choose from: every frame logged so far, or the frame of the action alone.
ALL_FRAMES, CURRENT_FRAME = "all", "current"
SELECTED, THROUGH_ONLY, CURRENT_ONLY = "selected", "through_only", "current_frame"
#: The agent is at a node when it stands this close to the node's goal point -- where a planner would send it to look.
VISIT_M = None  # derive from the live converter and the recording's resolution


@dataclass(frozen=True)
class Variant:
    """One way of choosing frames, replayed beside the others over the same nodes."""

    name: str
    settings: ViewSettings
    frames: str = ALL_FRAMES
    about: str = ""


def variants_for(settings: ViewSettings) -> Tuple[Variant, ...]:
    """The selector as configured, its strict reading, and no memory at all."""
    return (Variant(SELECTED, settings, about="the selector as configured (at_weight %.2f)" % settings.at_weight),
            Variant(THROUGH_ONLY, replace(settings, at_weight=0.0),
                    about="only a frame that looks PAST the boundary counts (at_weight 0)"),
            Variant(CURRENT_ONLY, settings, frames=CURRENT_FRAME,
                    about="no frame log: only the frame of the action itself"))


@dataclass
class ScoringEvent:
    """One node scored: the action, the node as it stood, the frames it was scored on."""

    variant: str
    step: int
    floor_id: int
    node: FrontierNode
    first_step: int
    pose: AgentPose
    views: NodeViews
    hindsight: Optional[Dict] = None
    later: Optional[Dict] = None

    def describe(self) -> str:
        """One line: the action, the variant, the node and what each chosen frame shows of it."""
        return "step %3d  %-13s node %3d (%3d cells, %d part%s)  %s" % (
            self.step, self.variant, self.node.node_id, self.node.size_cells, self.node.parts,
            "" if self.node.parts == 1 else "s",
            "  ".join("%s seen %.0f%% past %.0f%% at %.1f m" % (
                view.name, 100 * view.seen_fraction, 100 * view.through_fraction, view.range_m)
                for view in self.views.views))


@dataclass
class EpisodeReplay:
    """Everything one replayed episode produced; the hindsight, the metrics and the sheets read it."""

    directory: Path
    episode: Dict
    maps: MapAtStep
    frames: EpisodeFrames
    variants: Tuple[Variant, ...]
    node_settings: NodeSettings
    #: One record per action: its nodes, and whether the rebuilt inventory was the recorded one.
    steps: List[Dict] = field(default_factory=list)
    events: Dict[str, List[ScoringEvent]] = field(default_factory=dict)
    ledgers: Dict[str, ScoreLedger] = field(default_factory=dict)
    #: ``{variant: {node_id: NodeViews}}`` -- what the selector last said of every node it was asked about.
    last_views: Dict[str, Dict[int, NodeViews]] = field(default_factory=dict)
    #: ``{node_id: (step, floor_id, node, agent pose)}`` -- every node as it stood on the last action it was present.
    last_nodes: Dict[int, Tuple[int, int, FrontierNode, AgentPose]] = field(default_factory=dict)
    checked: Dict[tuple, int] = field(default_factory=dict)
    first_frame: int = 0
    capture_visits: Optional[Dict[int, tuple]] = None

    def world(self, step: int, floor_id: int):
        """``(world, settled)`` -- the occupancy grid and the settled unknown as they stood after action ``step``."""
        grid, settled, _ = self.maps.at(step, floor_id)
        return grid_world(grid, self.maps), settled

    def offered(self, variant: Variant, step: int) -> List[FrameRecord]:
        """The frames ``variant`` may choose from at action ``step``."""
        offered = self.frames.until(step) if variant.frames == ALL_FRAMES else self.frames.at(step)
        return self.fenced(offered, step)

    def fenced(self, records, step):
        if self.capture_visits is None:
            return records
        visit = self.capture_visits.get(step)
        return [r for r in records if visit is not None and self.capture_visits.get(r.step) == visit]


def grid_world(grid, maps: MapAtStep) -> OccupancyGrid2D:
    """A journal layer as the occupancy grid the method reads."""
    return OccupancyGrid2D(grid, OccupancyGrid2DParams(maps.resolution, maps.origin[0], maps.origin[1], "world"),
                           values=VALUES)


@dataclass(frozen=True)
class PlanningInputs:
    """What the frontier inventory of one recorded action is built on, whichever rule partitions it.

    Attributes:
        world: The occupancy grid of the action.
        settled: ``(H, W)`` bool, the unknown the search has settled.
        labels: The room partition of the action.
        overlay: ``world`` with the settled unknown written occupied: the
            grid the frontier is read from (``SightLedger.overlay``).
        cost: The planner's cost array at the floor standoff.
        preferred: The cost array at the preferred standoff.
    """

    world: OccupancyGrid2D
    settled: object
    labels: object
    overlay: OccupancyGrid2D
    cost: object
    preferred: object


def planning_inputs_at(maps: MapAtStep, planner: WeightedAStarPlanner2D, step: int, floor_id: int) -> PlanningInputs:
    """The map of one recorded action and the cost grids the policy reads on it (``SceneGraph.refresh_accessibility``)."""
    grid, settled, labels = maps.at(step, floor_id)
    world = grid_world(grid, maps)
    overlay = grid.copy()
    overlay[settled & (grid == VALUES.unknown)] = VALUES.occupied
    params = planner.params
    cost = assemble_cost_grid(planner.fields_for(world), params, params.inflate_floor_m)[0]
    return PlanningInputs(world, settled, labels, grid_world(overlay, maps), cost, planner.cost_for(world)[0])


def inventory_of(inputs: PlanningInputs, pose: AgentPose, *, partition='baseline') -> FrontierInventory:
    """The frontier inventory the policy builds on ``inputs`` from ``pose``, under one partition."""
    return accessible_frontiers(inputs.world, inputs.cost, inputs.labels, (pose.x, pose.y), pose.yaw, None,
                                preferred_cost=inputs.preferred, frontier_world=inputs.overlay, partition=partition)


def inventory_at(maps: MapAtStep, planner: WeightedAStarPlanner2D, step: int, floor_id: int, pose: AgentPose,
                 *, partition='baseline'):
    """``(world, settled, inventory)`` of one recorded action: the frontier inventory rebuilt on the map of that action.

    As the policy builds it (``SceneGraph.refresh_accessibility``): reachable
    at the planner's floor standoff, distances at the preferred standoff
    where that reaches, the frontier read with the settled unknown closed.
    """
    inputs = planning_inputs_at(maps, planner, step, floor_id)
    return inputs.world, inputs.settled, inventory_of(inputs, pose, partition=partition)


def same_as_recorded(row: Dict, step: int, inventory: FrontierInventory) -> Optional[bool]:
    """Whether the rebuilt inventory has the frontier goals the recording lists for this action; None when it cannot be told.

    The recording's snapshot carries the inventory the policy last built and
    the action it built it on (``frontier_inventory_step``). Between rebuilds
    -- a committed transit refreshes its geometry every few actions -- the
    snapshot is older than the map, and nothing is compared. A goal is
    compared by the cluster it stands for: its cell and its size.
    """
    search = (row.get("method") or {}).get("search") or {}
    goals = search.get("frontier_goals")
    if goals is None or search.get("frontier_inventory_step") != step:
        return None
    recorded = sorted((int(goal["cell"][0]), int(goal["cell"][1]), int(goal["size_cells"])) for goal in goals)
    return recorded == sorted((goal.cell[0], goal.cell[1], goal.size_cells) for goal in inventory.goals)


def replay(directory, frames_root=None, camera=None, view_settings: Optional[ViewSettings] = None,
           node_settings: Optional[NodeSettings] = None, method_settings: Optional[RPTSettings] = None,
           variants: Optional[Sequence[Variant]] = None, visit_m: Optional[float] = VISIT_M, min_age_steps: int = 0,
           verbose: bool = False, lifecycle: Optional[LifecycleSettings] = None) -> EpisodeReplay:
    """Walk the recording in ``directory`` and score its frontier nodes under every variant.

    Args:
        directory: A recording directory (``.../recordings/<key>``) with a map journal.
        frames_root: A frame log root (or one episode's folder); None takes
            one frame per recorded action at its recorded pose.
        camera: ``hm3d`` or ``mp3d``; by default the frame log's own camera,
            else the benchmark's by the scene id.
        view_settings: The selector's settings (the ``selected`` variant's).
        node_settings: What a frontier node is.
        method_settings: The method's settings, for the planner the frontier
            inventory is qualified by.
        variants: The variants to replay; :func:`variants_for` by default.
        visit_m: The agent is at a node within this distance of its goal point.
        min_age_steps: Actions a node must have been there before it is scored (``ScoreLedger.min_age_steps``).
        verbose: Print every scoring as it happens.

    Returns:
        The :class:`EpisodeReplay`.

    Raises:
        SystemExit: Without a map journal, or with a frame log that is not this recording's.
    """
    directory = Path(directory)
    maps = MapAtStep(directory)
    if not maps.exact:
        raise SystemExit("%s has no map_journal.npz: the map of each action cannot be replayed" % directory)
    episode = load_json(directory, "episode.json") or {}
    rows = load_rows(directory)
    config = (load_json(directory.parent.parent, 'run.json') or {}).get('config', {}).get('method', {})
    if lifecycle is None:
        lifecycle = (method_settings.frontier_lifecycle if method_settings is not None else
                     LifecycleSettings(**config.get('frontier_search', {}).get('lifecycle', {'mode': 'legacy'})))
    if visit_m is None:
        visit_m = config.get('converter', {}).get('goal_tolerance_m', ActionConverterParams().goal_tolerance_m) + maps.resolution
    node_settings = node_settings or NodeSettings()
    variants = tuple(variants) if variants is not None else variants_for(view_settings or ViewSettings())
    variants = tuple(replace(v, settings=lifecycle.limit_views(v.settings)) for v in variants)
    replayed = EpisodeReplay(directory, episode, maps, load_frames(directory, rows, episode, frames_root, camera),
                             variants, node_settings,
                             events={variant.name: [] for variant in variants},
                             ledgers={variant.name: ScoreLedger(min_age_steps=min_age_steps, lifecycle=lifecycle) for variant in variants},
                             last_views={variant.name: {} for variant in variants})
    planner = WeightedAStarPlanner2D((method_settings or RPTSettings()).planner_params())
    anchored = lifecycle.mode != 'legacy'
    registry = AnchoredRegistry(lifecycle, settings=node_settings) if anchored else node_settings.registry()
    paused = False
    visit = None
    if any("visual_multifloor" in (row.get("method") or {}) for row in rows):
        replayed.capture_visits = {}
    for row in rows:
        step, pose = int(row["step"]), pose_of(row)
        floor_id = int((row.get("method") or {}).get("floor_id", 0) or 0)
        if replayed.capture_visits is not None:
            method = row.get("method") or {}
            visual = method.get("visual_multifloor") or {}
            tag = visual.get("frame") or {}
            if (not tag.get("eligible") or tag.get("step") != step or tag.get("floor_id") != floor_id
                    or tag.get("epoch") != visual.get("epoch") or tag.get("kind") not in ("stable", "approach", "inspection")
                    or visual.get("inventory_step") != step or visual.get("inventory_floor") != floor_id):
                replayed.steps.append(dict(step=step, floor=floor_id, clusters=0, nodes=[], cells=[], as_recorded=None))
                continue
            current = (floor_id, tag["epoch"])
            replayed.capture_visits[step] = current
            if current != visit:
                replayed.first_frame = step
                if visit is not None:
                    # Registry retains dead faces per floor. A returning ID must still earn new scores.
                    for ledger in replayed.ledgers.values():
                        ledger.nodes.clear()
                    replayed.checked.clear()
                visit = current
        world, settled, inventory = inventory_at(maps, planner, step, floor_id, pose, partition=lifecycle.partition)
        if anchored:
            method = row.get('method') or {}
            search = method.get('search') or {}
            spawn = search.get('spawn_paused', method.get('pipeline_variant') == 'rpt' and
                               search.get('frontier_inventory_step', step) != step)
            if paused and not spawn:
                for ledger in replayed.ledgers.values():
                    for i, record in ledger.nodes.items():
                        ledger.retire(i, record.first_step, step, 'spawn_reset')
                registry = AnchoredRegistry(lifecycle, registry.next_id, node_settings)
                replayed.first_frame = step
            paused = spawn
            if spawn or (method.get('floor_atlas') or {}).get('in_transition'):
                nodes = []
            else:
                slot = maps.slot_of(floor_id)
                raw = world
                if 'slot_%d_observed_steps' % slot in maps.journal:
                    raw = grid_world(replay_journal(maps.journal, slot, 'observed', step, maps.shape, -1), maps)
                nodes = registry.update(world, inventory.clusters, floor_id, step, (pose.x, pose.y), visit_m,
                                        settled=settled, observed=raw, distances=inventory.distance_m)
                for track in registry.retirements:
                    for ledger in replayed.ledgers.values():
                        ledger.retire(track.birth.node_id, track.born, step, track.reason)
                nodes = [registry.by_id[n.node_id].birth for n in nodes]
        else:
            nodes = frontier_nodes(world, inventory.clusters, registry, floor_id, node_settings)
        replayed.last_nodes.update({node.node_id: (step, floor_id, node, pose) for node in nodes})
        replayed.steps.append({"step": step, "floor": floor_id, "clusters": len(inventory.clusters),
                               "nodes": [node.node_id for node in nodes], "cells": [node.size_cells for node in nodes],
                               "as_recorded": same_as_recorded(row, step, inventory)})
        for variant in variants:
            for event in _score(replayed, variant, world, settled, nodes, step, floor_id, pose, visit_m):
                if verbose:
                    print(event.describe())
    return replayed


def _score(replayed: EpisodeReplay, variant: Variant, world, settled, nodes: Sequence[FrontierNode], step: int,
           floor_id: int, pose: AgentPose, visit_m: float) -> List[ScoringEvent]:
    """One action of one variant under the score-once rule; returns the scorings it made."""
    ledger = replayed.ledgers[variant.name]
    by_id = {node.node_id: node for node in nodes}
    ledger.observe(step, by_id)
    anchored = ledger.lifecycle.mode != 'legacy'
    if not anchored:
        for node in nodes:
            if math.dist((pose.x, pose.y), node.xy) <= visit_m:
                ledger.mark_visited(node.node_id, step)
    pending = [by_id[node_id] for node_id in ledger.pending()]
    if not pending and not ledger.upgradable():
        return []
    offered = [r for r in replayed.offered(variant, step) if r.step >= replayed.first_frame]
    choose = initial_views if anchored else select_views
    views = choose(world, pending, offered, replayed.frames.camera, variant.settings, settled,
                   reference_z=pose.z, fill=ledger.accumulating)
    replayed.last_views[variant.name].update(views)
    scored = []
    records = {r.name: r for r in replayed.fenced(replayed.frames.until(step), step) if r.step >= replayed.first_frame}

    def accept(i, chosen, upgrade=False):
        ledger.mark_scored(i, step, chosen.names, upgrade=upgrade, evidence=dict(quality=chosen.score, through=chosen.through_fraction,
                           poses=[pose_key(records[n]) for n in chosen.names]))
        replayed.last_views[variant.name][i] = chosen
        scored.append(ScoringEvent(variant.name, step, floor_id, by_id[i], ledger.nodes[i].first_step, pose, chosen))

    for i in ledger.due(views):
        accept(i, views[i])
    for i in ledger.upgradable():
        rec = ledger.nodes[i]
        if any(n not in records for n in rec.frames):
            continue
        since = max(rec.history[-1]['step'], replayed.checked.get((variant.name, i), -1))
        if since >= step:
            continue
        candidates = records if variant.frames == ALL_FRAMES else {r.name: r for r in offered + [records[n] for n in rec.frames]}
        retained = replayed.last_views[variant.name][i].views if ledger.accumulating else ()
        if any(v.name not in records for v in retained):
            continue
        update = challenger(world, by_id[i], candidates, rec.history, since, replayed.frames.camera,
                            variant.settings, settled, pose.z, retained=retained)
        if update and variant.frames == CURRENT_FRAME:
            just_now = select_views(world, [by_id[i]], offered, replayed.frames.camera, variant.settings, settled, pose.z)
            update = just_now[i], update[1]
        if update and ledger.improved(i, *update):
            rec.upgrade_attempts += 1
            accept(i, update[0], True)
            if not ledger.accumulating:
                break
        replayed.checked[variant.name, i] = step
    replayed.events[variant.name].extend(scored)
    return scored


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("recordings", nargs="+", type=Path, help="Recording directories (.../recordings/<key>)")
    parser.add_argument("--frames", type=Path, default=None,
                        help="A frame log root (OBJNAV_FRAME_LOG_DIR of the run); without it one frame per recorded action")
    parser.add_argument("--camera", choices=("hm3d", "mp3d"), default=None, help="By default the frame log's, else by scene id")
    parser.add_argument("--json", type=Path, default=None, help="Write the full result here")
    parser.add_argument("--sheets", type=Path, default=None, help="Write a contact sheet per scored node under this directory")
    parser.add_argument("--max-sheets", type=int, default=40, help="Contact sheets per episode at most")
    parser.add_argument("--at-weight", type=float, default=None, help="ViewSettings.at_weight of the selected variant")
    parser.add_argument("--max-range", type=float, default=None, help="ViewSettings.max_range_m")
    parser.add_argument("--max-frames", type=int, default=None, help="ViewSettings.max_frames")
    parser.add_argument("--corner-slack", type=int, default=None, help="ViewSettings.corner_slack_cells")
    parser.add_argument("--min-cells", type=int, default=None, help="NodeSettings.min_cells")
    parser.add_argument('--lifecycle', choices=('legacy', 'anchor', 'upgrade', 'three_view'),
                        help='Default: profile in run.json, legacy for old recordings')
    parser.add_argument("--min-age", type=int, default=0,
                        help="Actions a node must have been there before it is scored (0: the action it appears)")
    parser.add_argument("--no-hindsight", action="store_true", help="Skip what the chosen frames showed of the space mapped later")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print every scoring")
    return parser


def settings_from(args) -> Tuple[ViewSettings, NodeSettings]:
    """The selector's and the nodes' settings with the command line's overrides."""
    view = {name: value for name, value in (("at_weight", args.at_weight), ("max_range_m", args.max_range),
                                            ("max_frames", args.max_frames),
                                            ("corner_slack_cells", args.corner_slack)) if value is not None}
    node = {} if args.min_cells is None else {"min_cells": args.min_cells}
    return ViewSettings(**view), NodeSettings(**node)


def main(argv=None):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_view_hindsight as hindsight
    from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_view_metrics as metrics
    args = build_parser().parse_args(argv)
    view_settings, node_settings = settings_from(args)
    if args.sheets is not None and args.frames is None:
        raise SystemExit("--sheets draws the chosen frames: give the run's frame log with --frames")
    results = []
    for directory in args.recordings:
        replayed = replay(directory, args.frames, args.camera, view_settings, node_settings,
                          min_age_steps=args.min_age, verbose=args.verbose,
                          lifecycle=LifecycleSettings(mode=args.lifecycle) if args.lifecycle else None)
        if not args.no_hindsight:
            hindsight.add_hindsight(replayed)
            hindsight.add_patience(replayed)
        result = metrics.summarise(replayed)
        results.append(result)
        print(metrics.report(result))
        if args.sheets is not None:
            from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_view_sheets as sheets
            written = sheets.write_sheets(replayed, args.sheets / directory.name, limit=args.max_sheets)
            print("%d contact sheet%s under %s" % (len(written), "" if len(written) == 1 else "s", args.sheets / directory.name))
    if len(results) > 1:
        print(metrics.report(metrics.pooled(results)))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"episodes": results, "pooled": metrics.pooled(results) if len(results) > 1 else None},
                                        indent=1, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
