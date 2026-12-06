"""Shared prepared-environment execution; dataset loading and scoring stay in adapters."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Optional

from sparx_agency.core.planning.objnav.action_converter.params import ActionConverterParams
from sparx_agency.core.planning.objnav.agent.headless_agent import HeadlessObjNavAgent
from sparx_agency.core.planning.objnav.agent.params import HeadlessAgentParams
from sparx_agency.tasks.planning.objnav_benchmark.kinematics import KinematicTolerance
from sparx_agency.tasks.planning.objnav_benchmark.logger import MetricsLogger
from sparx_agency.tasks.planning.objnav_benchmark.results_io import strict_json
from sparx_agency.tasks.planning.objnav_benchmark.runner import run_benchmark
from sparx_agency.tasks.planning.objnav_benchmark_runtime.durable_episode import finish_recording
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.standard_inputs import (
    StandardInputAgent, uses_standard_inputs)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import (
    check_frozen_configuration, select_episodes, source_fingerprint,
)


@dataclass(frozen=True)
class EvaluationSettings:
    """Conservative harness defaults; each adapter declares any protocol differences."""

    require_stop_for_success: bool = True
    path_length_dimension: str = "3d"
    path_length_epsilon_m: float = 0.0
    path_tolerance_m: Optional[float] = 1e-3
    kinematics: Optional[KinematicTolerance] = field(default_factory=KinematicTolerance)
    on_agent_error: str = "record"


def evaluation_configuration(config, episode_ids, settings=None, *, policy):
    """Bind supplied model/data/protocol metadata to actual source, selection and options."""
    options = settings or EvaluationSettings()
    describe = getattr(policy, "configuration", None)
    converter = getattr(policy, "converter_params", ActionConverterParams())
    actual = {"selected_episode_ids": list(select_episodes(episode_ids)),
              "evaluation": asdict(options), "source_sha256": source_fingerprint(),
              "policy": describe() if describe is not None else {"method": policy.name},
              "agent_converter": asdict(converter)}
    # Compare the serialized contract: tuples and JSON lists represent the same
    # configuration after a saved lock/run manifest is read back for resumption.
    result = json.loads(strict_json(dict(config), "evaluation configuration"))
    actual = json.loads(strict_json(actual, "prepared evaluation configuration"))
    for key, value in actual.items():
        if key in result and result[key] != value:
            raise ValueError("Prepared configuration changed: " + key)
        result[key] = value
    return result


def run_evaluation(env, policy, label_mapper, *, output, config, settings=None,
                   episode_ids=None, resume=False, accept_changes=(), frozen_lock=None,
                   expected_episode_ids=None, record=False, video_fps=6,
                   writer_factory=None, save_frames=False, dashboard=True, progress=None,
                   wrap_env=None, agent_class=HeadlessObjNavAgent, record_video=True):
    """Run the exact prepared policy, optionally locked/recorded, and close the env.

    Adapters own data loading, published episode identities, model provisioning,
    camera/body/action specifications, privileged measurements and preflight.
    No simulator or model is launched/downloaded here. A frozen lock is checked
    against THIS execution configuration before output creation or environment
    reset, never only against an earlier preflight.

    ``accept_changes`` names the top-level frozen-config keys a ``resume`` may
    differ in from the recorded run (:class:`MetricsLogger`); the adapter
    restricts them to provenance and self-checks, and the logger writes what
    differed into ``run.json``.

    ``wrap_env(env, logger)`` may return a pass-through wrapper (live progress, say) applied
    beneath the recorder; ``agent_class`` swaps the headless agent for a variant with the
    same constructor (the lean-record one). Neither can change what the policy sees.

    Extra evaluator telemetry is recorder-only and optional. The policy sees
    only ObjNavObservation. Recording preserves the converter settings used by
    route commitment; wrappers do not silently construct a different controller.

    An optional ``progress(index, total, row)`` is called after each scored
    episode, for an adapter's console line. It receives the recorded row the
    logger wrote, never evaluator telemetry the policy may not see.
    ``save_frames`` (with ``record``) also keeps every dashboard frame as a JPEG
    still beside the video; see :class:`EpisodeRecorder`. ``record_video=False``
    (with ``record``) is the log-only recording: every step log and map journal,
    no dashboard frame rendered, no video, stills or review page.
    """
    options = settings or EvaluationSettings()
    recorder = None
    active_env = env
    try:
        ids = select_episodes(env.episode_ids() if episode_ids is None else episode_ids)
        if expected_episode_ids is not None and ids != select_episodes(expected_episode_ids):
            raise ValueError("Selection differs from the required published episode identities")
        prepared = evaluation_configuration(config, ids, options, policy=policy)
        durable = os.environ.get('OBJNAV_DURABLE_RECORDINGS') == '1'
        if durable:
            if not record or record_video or save_frames or not hasattr(env, 'evaluation_diagnostics'):
                raise ValueError('durable recordings require a log-only evaluation with diagnostics')
            prepared['checkpoint_protocol'] = 'artifacts-before-score/v1'
        if frozen_lock is not None:
            check_frozen_configuration(prepared, frozen_lock,
                                       expected_episode_ids=expected_episode_ids)
        converter = getattr(policy, "converter_params", ActionConverterParams())
        params = HeadlessAgentParams(converter=converter)
        output = Path(output).expanduser()
        strict_inputs = uses_standard_inputs(prepared, policy, record=record)
        # MetricsLogger claims the output/resume lock before any video is written.
        with MetricsLogger(output, prepared, resume=resume, accept_changes=tuple(accept_changes)) as logger:
            if wrap_env is not None:
                active_env = wrap_env(env, logger)
            if record:
                from sparx_agency.tasks.planning.objnav_benchmark_runtime.dashboard import write_live_page
                from sparx_agency.tasks.planning.objnav_benchmark_runtime.recording import (
                    EpisodeRecorder, PolicyProbe, RecordingAgent, RecordingEnv, VideoSink,
                )
                if record_video:
                    write_live_page(output)
                recorder = EpisodeRecorder(output, policy, fps=video_fps,
                                           writer_factory=writer_factory or VideoSink,
                                           save_frames=save_frames, video=record_video,
                                           frontier_clusters=(prepared.get("recording") or {}).get("frontier_clusters", False))
                probe = PolicyProbe(policy)
                agent = RecordingAgent(agent_class(probe, label_mapper, params, name=policy.name),
                                       probe, recorder)
                active_env = RecordingEnv(active_env, recorder)
            else:
                agent = agent_class(policy, label_mapper, params, name=policy.name)
                if strict_inputs:
                    agent = StandardInputAgent(agent)

            def on_episode(index, total, row):
                """The recorder's own hook, and the caller's, in that order.

                An adapter's CLI is the only thing that can tell a person how a
                thousand-episode run is going, so the caller gets a hook too --
                but it never displaces the recorder's, which finishes writing
                the episode's artifacts.
                """
                if recorder is not None and not durable:
                    recorder.complete(row)
                if progress is not None:
                    progress(index, total, row)

            summary = run_benchmark(
                active_env, agent, logger=logger, episode_ids=ids, progress=on_episode,
                before_commit=(lambda row: finish_recording(recorder, env, row)) if durable else None,
                require_stop_for_success=options.require_stop_for_success,
                path_length_dimension=options.path_length_dimension,
                path_length_epsilon_m=options.path_length_epsilon_m,
                path_tolerance_m=options.path_tolerance_m, kinematics=options.kinematics,
                on_agent_error=options.on_agent_error)
        if record and dashboard and record_video:
            from sparx_agency.tasks.planning.objnav_benchmark_runtime.dashboard import write_dashboard
            write_dashboard(output)
        return summary
    finally:
        try:
            if recorder is not None:
                recorder.close()
        finally:
            active_env.close()
