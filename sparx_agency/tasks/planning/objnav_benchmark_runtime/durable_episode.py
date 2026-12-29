"""Commit log-only Habitat recordings before their fsynced score, never the reverse."""
import math
import os
import time

from sparx_agency.tasks.planning.objnav_benchmark.results_io import strict_json, write_atomically


def infrastructure_error(row):
    """A dead server or allocator is not a failed STOP. Invalid model answers remain observations."""
    error = (row.agent_error or '').lower()
    if any(s in error for s in ('memoryerror', 'out of memory', 'bad_alloc', 'cannot allocate memory')):
        return row.agent_error
    fallback = (row.agent_info.get('policy') or {}).get('exploration_fallback') or {}
    for event in fallback.get('failures', ()):
        if event.get('kind') == 'frontier_vlm' and any(s in event['error'] for s in (
                'LLM request timed out', 'LLM request failed', 'unexpected Ollama reply')):
            return event['error']
    return None


def sync_path(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def finish_recording(recorder, env, row):
    """The recording directory is replaceable until the caller appends the score journal."""
    directory = recorder.episode_dir
    recorder.complete(row)
    diagnostics = {k: None if isinstance(v, float) and not math.isfinite(v) else v
                   for k, v in env.evaluation_diagnostics().items()}
    write_atomically(directory / 'evaluation.json', strict_json(dict(diagnostics, episode_id=row.episode_id),
                                                                 'evaluator diagnostics'))
    error = infrastructure_error(row)
    if os.environ.get('MP3D_ACTION_TRACE') == '1':
        from .inference_trace import seal_steps
        for name in ('episode.json', 'trajectory.csv', 'map_journal.npz', 'metrics.json', 'floor_panels.json'):
            if not (directory / name).stat().st_size:
                raise ValueError('Missing recording: %s/%s' % (directory, name))
        error = seal_steps(directory, row) or error
    for path in directory.iterdir():
        if path.is_file():
            sync_path(path)
    sync_path(directory)
    sync_path(directory.parent)
    if error:
        attempts = recorder.root / 'failed_attempts'
        attempts.mkdir(exist_ok=True)
        where = attempts / ('%s-%d' % (directory.name, time.time_ns()))
        directory.rename(where)
        raise RuntimeError('uncommitted episode %s: %s; evidence: %s' % (row.episode_id, error, where))
