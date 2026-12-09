"""Survey frontier partitions on recorded maps, offline: what each rule asks about, what it leaves out and what it asks twice.

A partition (``core/planning/exploration/frontier_partitions``) decides which
frontier cells form one question to the model. Whether a rule finds the
target sooner is a question for a navigation run; what the rule DOES to the
frontier is not, and can be read from recordings alone, on the maps and
along the routes the benchmark already flew. This module walks them, for
any set of rules, on the same actions:

* **the map of every ``--every``-th recorded action** -- the policy's own
  frontier, reachable and with the settled unknown closed -- on which each
  rule is asked how many questions it holds, how much of the frontier they
  cover and where the rest went, and what a question is like;
* **the route**, every action, through the method's own anchored registry,
  view selector and score-once ledger (``frontier_view_replay.replay``):
  how many node ids an episode makes and how many model calls that is.

What each number means is in ``frontier_partition_measures``, which takes
them.

**What this is not.** The route is the recorded policy's, flown under the
partition it was recorded with: a rule that asks other questions would have
walked elsewhere and met other frontiers. And the replay offers a node its
frames on every action, where the live policy scores at planning
boundaries. These are properties of a rule on a fixed sample of maps --
design evidence, and the reason to expect a difference in a paired
navigation run, not a substitute for one.

Usage::

    python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_partition_survey <recording dir> [...]
        [--sample <campaign root> --per-scene N] [--partitions NAME ...] [--every N] [--jobs N]
        [--no-replay] [--json out.json]

The replay of a long episode is slow under a rule that makes many nodes
that are never scored (each is offered every frame, every action): minutes
an episode. ``--no-replay`` reads the maps alone, in seconds.

Reads only; writes nothing into a recording. Python 3.9 syntax.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Sequence

from sparx_agency.core.planning.exploration.frontier_partitions import PARTITIONS
from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings, ViewSettings
from sparx_agency.core.planning.object_search.settings import RPTSettings
from sparx_agency.core.planning.planners.astar.weighted_planner_2d import WeightedAStarPlanner2D
from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_partition_measures as measures
from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_view_metrics as metrics
from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_view_replay as replay_tool
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_view_frames import pose_of
from sparx_agency.tasks.planning.objnav_benchmark_runtime.review_recording import MapAtStep
from sparx_agency.tasks.planning.objnav_benchmark_runtime.room_extent_replay import load_rows


def sample_recordings(root, per_scene: int) -> List[Path]:
    """The first ``per_scene`` recordings, by name, of every scene under ``root`` that has a map journal.

    A fixed rule, so a survey names its sample by a root and a number.
    """
    chosen: List[Path] = []
    for scene in sorted(path.parent for path in Path(root).rglob("recordings") if path.is_dir()):
        found = sorted(path.parent for path in (scene / "recordings").glob("*/map_journal.npz"))
        chosen.extend(found[:per_scene])
    return chosen


def survey_maps(directory, partitions: Sequence[str], every: int = 5) -> Dict[str, Dict]:
    """``{partition: tally}`` over every ``every``-th recorded action of one recording."""
    directory = Path(directory)
    maps = MapAtStep(directory)
    if not maps.exact:
        raise SystemExit("%s has no map_journal.npz: the map of each action cannot be replayed" % directory)
    planner = WeightedAStarPlanner2D(RPTSettings().planner_params())
    tallies = {name: measures.new_tally() for name in partitions}
    for row in load_rows(directory)[::max(1, int(every))]:
        step, pose = int(row["step"]), pose_of(row)
        floor_id = int((row.get("method") or {}).get("floor_id", 0) or 0)
        inputs = replay_tool.planning_inputs_at(maps, planner, step, floor_id)
        masks = measures.reachable_frontier(inputs, pose)
        if masks is None or not masks[0].any():
            continue
        for name in partitions:
            measures.tally_decision(tallies[name], name, inputs, pose, masks)
    return tallies


def survey_route(directory, partition: str) -> Dict:
    """One recording replayed under ``partition`` through the anchored registry and the score-once ledger."""
    replayed = replay_tool.replay(directory, lifecycle=LifecycleSettings(mode="anchor", partition=partition),
                                  variants=[replay_tool.Variant(measures.SELECTED, ViewSettings())])
    result = metrics.summarise(replayed)
    result.pop("scorings", None)
    result["repeats"] = measures.repeated_questions(replayed.events[measures.SELECTED])
    return result


def _maps_job(job):
    directory, partitions, every = job
    return str(directory), survey_maps(directory, partitions, every)


def _route_job(job):
    directory, partition = job
    return str(directory), partition, survey_route(directory, partition)


def _run(work, jobs_to_do: Sequence, workers: int, what: str, progress: bool) -> List:
    """``work`` over every job, in the jobs' own order whatever order they finish in; one line a job on stderr."""
    results: List = [None] * len(jobs_to_do)
    started = time.monotonic()

    def done(index, result):
        results[index] = result
        if progress:
            finished = sum(1 for r in results if r is not None)
            print("%s %d/%d  %4.0f s  %s" % (what, finished, len(jobs_to_do), time.monotonic() - started,
                                              "  ".join(str(part) for part in result[:-1])),
                  file=sys.stderr, flush=True)

    if workers > 1 and len(jobs_to_do) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(work, job): index for index, job in enumerate(jobs_to_do)}
            for future in as_completed(pending):
                done(pending[future], future.result())
    else:
        for index, job in enumerate(jobs_to_do):
            done(index, work(job))
    return results


def survey(recordings: Sequence, partitions: Sequence[str] = PARTITIONS, every: int = 5, jobs: int = 1,
           route: bool = True, progress: bool = False) -> Dict:
    """Survey ``partitions`` over ``recordings``.

    Args:
        recordings: Recording directories (``.../recordings/<key>``) with a map journal.
        partitions: The rules to compare, each on the same actions.
        every: Read the map of every this-many-th recorded action.
        jobs: Worker processes. A recording's map survey is one job; each
            (recording, partition) replay is another.
        route: Also replay each recording along its route under every partition.
        progress: Print a line on stderr as each job finishes.

    Returns:
        ``{"recordings", "partitions", "every", "maps": {name: numbers}, "route": {name: numbers} or None,
        "tallies": {name: tally}}``.

    Raises:
        ValueError: For a partition that is not registered.
    """
    recordings = [Path(directory) for directory in recordings]
    partitions = list(partitions)
    unknown = [name for name in partitions if name not in PARTITIONS]
    if unknown:
        raise ValueError("unknown frontier partition %s; choose from %s" % (", ".join(unknown), ", ".join(PARTITIONS)))
    map_jobs = [(directory, partitions, every) for directory in recordings]
    route_jobs = [(directory, name) for directory in recordings for name in partitions] if route else []
    map_results = _run(_maps_job, map_jobs, jobs, "maps", progress)
    route_results = _run(_route_job, route_jobs, jobs, "route", progress)
    tallies = {name: measures.new_tally() for name in partitions}
    for _, by_name in map_results:
        for name in partitions:
            tallies[name] = measures.add_tallies(tallies[name], by_name[name])
    routes = None
    if route:
        routes = {name: measures.summarise_route([result for _, which, result in route_results if which == name])
                  for name in partitions}
    return {"recordings": [str(directory) for directory in recordings], "partitions": partitions, "every": every,
            "maps": {name: measures.summarise_maps(tallies[name]) for name in partitions}, "route": routes,
            "tallies": tallies}


def _text(value, form="%s") -> str:
    return "n/a" if value is None else form % value


def _percent(value) -> str:
    return "n/a" if value is None else "%.1f%%" % (100.0 * value)


_ASKED_COLUMNS = (("questions", lambda m: _text(m["clusters_per_decision"], "%.2f")),
                  ("per 100 cells", lambda m: _text(m["per_100_cells"], "%.2f")),
                  ("asked about", lambda m: _percent(m["assigned"])),
                  ("left out by the rule", lambda m: _percent(m["left_out"])),
                  ("unreached", lambda m: _percent(m["unreached"])),
                  ("stranded", lambda m: _percent(m["stranded"])),
                  ("under the node floor", lambda m: _percent(m["under_node_floor"])))
_SHAPE_COLUMNS = (("reach p90", lambda m: _text(m["reach_p90_m"], "%.2f m")),
                  ("far", lambda m: _percent(m["far"])),
                  ("span p90", lambda m: _text(m["span_p90_m"], "%.2f m")),
                  ("over a view", lambda m: _percent(m["over_view"])),
                  ("over a visit", lambda m: _percent(m["over_visit"])),
                  ("facing", lambda m: _text(m["facing"], "%.3f")),
                  ("redundant", lambda m: _percent(m["redundant"])),
                  ("kernel p50 / p95", lambda m: "%s / %s ms" % (_text(m["kernel_ms_p50"], "%.1f"),
                                                                 _text(m["kernel_ms_p95"], "%.1f"))))
_ROUTE_COLUMNS = (("ids / 100 act.", lambda r: _text(r["ids_per_100_actions"], "%.1f")),
                  ("nodes / action", lambda r: _text(r["nodes_per_action"], "%.2f")),
                  ("calls / 100 act.", lambda r: _text(r["calls_per_100_actions"], "%.1f")),
                  ("scored", lambda r: _percent(r["scored_share"])),
                  ("score in hand", lambda r: _percent(r["score_in_hand"])),
                  ("gone soon", lambda r: _percent(r["gone_soon"])),
                  ("repeats", lambda r: _percent(r["repeats"])),
                  ("window", lambda r: _text(r["median_window_px"], "%.0f px")))


def _table(title, columns, numbers: Dict[str, Dict]) -> List[str]:
    lines = ["", title, "", "| partition | " + " | ".join(name for name, _ in columns) + " |",
             "|---|" + "---:|" * len(columns)]
    for name, record in numbers.items():
        lines.append("| `%s` | " % name + " | ".join(value(record) for _, value in columns) + " |")
    return lines


def report(result: Dict) -> str:
    """A survey as Markdown tables: what each rule asks about, what its questions are like, and the routes when replayed."""
    decisions = next(iter(result["maps"].values()))["decisions"] if result["maps"] else 0
    which = "every recorded action" if result["every"] == 1 else "every %dth recorded action" % result["every"]
    lines = ["%d recordings, the map of %s: %d decisions per partition." % (len(result["recordings"]), which, decisions)]
    lines += _table("**What is asked about** (shares of the reachable frontier cells)", _ASKED_COLUMNS, result["maps"])
    lines += _table("**What a question is like**", _SHAPE_COLUMNS, result["maps"])
    if result["route"]:
        first = next(iter(result["route"].values()))
        lines += _table("**Along the route** (%d episodes, %d actions; anchored ids, scored once)"
                        % (first["episodes"], first["actions"]), _ROUTE_COLUMNS, result["route"])
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("recordings", nargs="*", type=Path, help="Recording directories (.../recordings/<key>)")
    parser.add_argument("--sample", type=Path, action="append", default=[],
                        help="A campaign root: take the first --per-scene recordings of every scene under it")
    parser.add_argument("--per-scene", type=int, default=2, help="Recordings per scene taken from each --sample root")
    parser.add_argument("--partitions", nargs="+", default=list(PARTITIONS), choices=PARTITIONS, metavar="NAME",
                        help="The rules to compare (default: every one registered)")
    parser.add_argument("--every", type=int, default=5, help="Read the map of every this-many-th recorded action")
    parser.add_argument("--jobs", type=int, default=1, help="Worker processes")
    parser.add_argument("--no-replay", action="store_true", help="Maps only: skip the replay along each route")
    parser.add_argument("--json", type=Path, default=None, help="Write the full result here")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    recordings = list(args.recordings)
    for root in args.sample:
        recordings.extend(sample_recordings(root, args.per_scene))
    if not recordings:
        raise SystemExit("no recording given: name recording directories, or a campaign root with --sample")
    result = survey(recordings, args.partitions, every=args.every, jobs=args.jobs, route=not args.no_replay,
                    progress=True)
    print(report(result))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

