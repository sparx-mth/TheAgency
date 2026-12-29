"""Single-worker MP3D entry point with opt-in diagnostic I/O recording."""

import hashlib
import os
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from unittest.mock import patch

import numpy as np

from .. import recording
from ..component_trace import PANEL_HEIGHT, io, panel, snapshot
from sparx_agency.core.planning.object_search.frontier_search import search as frontier_module
from . import run


def fingerprint(array):
    a = np.ascontiguousarray(array)
    return {"shape": list(a.shape), "dtype": str(a.dtype), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


@contextmanager
def capture(policy):
    """Observe calls without rerunning any method. Restore hooks even on exceptions."""
    calls = {}
    with ExitStack() as stack:

        def watch(obj, method, key, inputs, outputs):
            original = getattr(obj, method)

            def wrapped(*args, **kwargs):
                before = inputs(*args, **kwargs)
                try:
                    answer = original(*args, **kwargs)
                except Exception as exc:
                    calls.setdefault(key, []).append(io(before, {"error": type(exc).__name__}))
                    raise
                calls.setdefault(key, []).append(io(before, outputs(answer)))
                return answer

            stack.enter_context(patch.object(obj, method, wrapped))

        solver = policy.solver

        class SolverProbe:
            def __getattr__(self, name):
                return getattr(solver, name)

            def __call__(self, candidates, instance):
                before = dict(
                    ids=list(instance.index_to_pid),
                    costs=instance.C.tolist(),
                    probabilities=instance.p.tolist(),
                    depot=instance.depot,
                    units=instance.units,
                )
                order = solver(candidates, instance)
                calls.setdefault("rpt", []).append(io(before, list(order)))
                return order

        stack.enter_context(patch.object(policy, "solver", SolverProbe()))

        def clusters(items):
            return [
                dict(
                    size=int(c.size),
                    goal=list(map(int, c.cell)),
                    rows=fingerprint(c.rows),
                    cols=fingerprint(c.cols),
                )
                for c in items
            ]

        watch(
            frontier_module,
            "accessible_frontiers",
            "extraction",
            lambda world, cost, mask, xy, yaw, ranking, **kw: dict(
                grid=fingerprint(world.grid),
                cost=fingerprint(cost),
                xy=xy,
                yaw=yaw,
                partition=kw.get("partition"),
            ),
            lambda inventory: clusters(inventory.clusters),
        )
        watch(
            policy.frontiers.registry,
            "update",
            "registry",
            lambda world, groups, floor, step, xy, arrival, **kw: dict(
                clusters=clusters(groups), floor=floor, step=step, xy=xy, arrival=arrival
            ),
            lambda nodes: [dict(id=n.node_id, xy=n.xy, anchor=n.anchor_xy) for n in nodes],
        )
        watch(
            policy.frontiers.ledger,
            "due",
            "ledger",
            lambda views: {str(i): dict(usable=v.usable, frames=v.names) for i, v in views.items()},
            list,
        )
        watch(
            policy.frontiers,
            "plan",
            "frontier_plan",
            lambda obs, world: dict(
                current=policy.frontiers.current,
                order=list(policy.frontiers.order),
                scores=dict(policy.frontiers.scores),
            ),
            lambda cmd: asdict(cmd) if cmd is not None else None,
        )
        watch(
            policy,
            "filter_action",
            "action_filter",
            lambda obs, action: dict(step=obs.step, proposed=action.name),
            lambda action: action.name,
        )
        watch(
            policy.mapping,
            "update",
            "mapping",
            lambda obs, *args, **kw: dict(pose=asdict(obs.pose), depth=fingerprint(obs.depth_m), options=kw),
            lambda world: fingerprint(world.grid),
        )
        watch(
            policy,
            "_confine",
            "floor_guard",
            lambda obs, world: fingerprint(world.grid),
            lambda world: fingerprint(world.grid),
        )
        for key in ("planner", "squeeze_planner", "standing_retry_planner"):
            watch(
                getattr(policy, key),
                "plan",
                key,
                lambda request, world: dict(request=asdict(request), grid=fingerprint(world.grid)),
                lambda result: dict(
                    ok=result.ok, path=[asdict(p) for p in result.path.points] if result.ok else []
                ),
            )
        watch(
            policy.frontiers,
            "_ask",
            "views",
            lambda obs, i, chosen, records, **kw: dict(
                node=i,
                frames=list(chosen.names),
                windows=[list(map(int, v.window)) for v in chosen.views],
                quality=chosen.score,
                through=chosen.through_fraction,
            ),
            bool,
        )
        watch(
            policy.vlm_client,
            "chat_json",
            "vlm",
            lambda system, user, *, image_jpeg: dict(
                system=system, user=user, image_sha256=hashlib.sha256(image_jpeg).hexdigest()
            ),
            lambda reply: reply,
        )
        watch(
            policy.kinematic,
            "command",
            "tracking",
            lambda obs, world, planner, command: dict(pose=asdict(obs.pose), command=asdict(command)),
            asdict,
        )
        yield calls


class ComponentAgent(recording.RecordingAgent):
    def act(self, observation):
        with capture(self.recorder.policy) as calls:
            self.recorder.calls = calls
            return super().act(observation)


class ComponentRecorder(recording.EpisodeRecorder):
    component_file = None

    def begin(self, episode, observation, telemetry):
        super().begin(episode, observation, telemetry)
        self.serial = 0
        self.event = None
        if self.enabled:
            self.component_file = (self.episode_dir / "components.jsonl").open("w", encoding="utf-8")

    def decision(self, observation, decision, command):
        self.command = command
        super().decision(observation, decision, command)

    def _frame(self, observation, decision, state, final=False):
        if not final:
            step = int(observation.step)
            row = dict(
                step=step,
                pose=asdict(observation.pose),
                method=state,
                decision=decision,
                command=asdict(self.command) if self.command is not None else None,
                audit=self.action_trace,
                frontier_geometry=self._inventory_frame[3] if self._inventory_frame else None,
            )
            records = self.policy._solver_records
            events = [
                dict(h, node_id=str(i))
                for i, node in self.policy.frontiers.ledger.nodes.items()
                for h in node.history
                if h["step"] == step
            ]
            self.event = snapshot(
                row,
                self.episode.episode_id,
                self.episode.target_category,
                dtg=self.display_telemetry.get("distance_to_goal_m"),
                revision="ZSON",
                solves=records[self.serial :],
                events=events,
            )
            self.serial = len(records)
            self.event["calls"] = self.calls
            self.event["components"]["observation"]["output"]["raw_rgb"] = fingerprint(observation.rgb)
            self.event["components"]["observation"]["output"]["raw_depth"] = fingerprint(observation.depth_m)
            self.component_file.write(recording.strict_json(self.event, "component I/O") + "\n")
            self.component_file.flush()
        super()._frame(observation, decision, state, final)

    def _render(self, *args, **kwargs):
        render = recording.render_dashboard

        def dashboard(*a, **kw):
            frame = render(*a, **kw)
            return np.vstack((frame, panel(self.event, frame.shape[1])))

        if self.video is None:
            width, height = recording.FRAME_SIZE
            self.video = self.writer_factory(
                self.episode_dir / "video.mp4", self.fps, size=(width, height + PANEL_HEIGHT)
            )
        with patch.object(recording, "render_dashboard", dashboard):
            super()._render(*args, **kwargs)

    def close(self):
        try:
            super().close()
        finally:
            if self.component_file is not None:
                self.component_file.close()
                self.component_file = None


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    with (
        patch.dict(os.environ, MP3D_ACTION_TRACE="1"),
        patch.object(recording, "RecordingAgent", ComponentAgent),
        patch.object(recording, "EpisodeRecorder", ComponentRecorder),
    ):
        return run.main(args + ["--record", "--record-frontier-clusters"])


if __name__ == "__main__":
    raise SystemExit(main())
