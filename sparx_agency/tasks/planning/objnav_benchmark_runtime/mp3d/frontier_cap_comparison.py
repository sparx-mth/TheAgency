"""Pin completed hard-64 arms and compare one new cumulative view cap. Never execute a reference arm."""
import csv
import io
import json
import os
from pathlib import Path
import sys

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark.run_lock import RunLock
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_set import sha
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, repair_tails, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import check_frozen_configuration, freeze_configuration

ARM = 'two_view'
CAP = 2
REFERENCE_RESULTS = 'paired_metrics_gain008_three_view.json'
MEASURES = ('target', 'SR', 'SPL', 'steps', 'calls', 'service_failures')


def compact(row):
    policy = row['agent_info']['policy']
    if row['agent_error'] or row['termination'] == 'agent_error':
        raise ValueError('agent error: ' + row['episode_id'])
    return dict(target=row['target_category'], SR=int(row['success']), SPL=row['spl'], steps=row['steps'],
                calls=policy['frontier_search']['calls'],
                service_failures=policy['exploration_fallback']['stats'].get('frontier_vlm_failures', 0))


def pin_reference(reference, output, ids, arms, tag):
    """Verify the published metrics against all 128 raw results. Pin inputs, not writable aliases to old arms."""
    if output == reference or output in reference.parents or reference in output.parents:
        raise ValueError('the new arm requires a separate run directory')
    experiment, admission = read(reference/'experiment.json'), read(reference/'admission.json')
    result, canary = read(reference/REFERENCE_RESULTS), read(reference/'gpu_canary.json')
    if (experiment['episode_ids'] != ids or read(reference/'ids.json') != ids or experiment['tag'] != tag
            or experiment['seed'] != result['seed'] or set(result['episodes']) != set(arms)
            or result['model_digest'] != admission['model']['digest'] or admission['model']['name'] != tag
            or canary['gpu']['digest'] != result['model_digest'] or canary['prompt_cache'] is not False
            or canary['request_slots'] != 1 or admission['placement']['backend'] != 'gpu'):
        raise ValueError('not the completed, cache-disabled hard-64 GPU reference')
    names = ['experiment.json', 'ids.json', 'admission.json', 'gpu_canary.json', REFERENCE_RESULTS]
    for arm in arms:
        published = result['episodes'][arm]
        if set(published) != set(ids):
            raise ValueError('incomplete published reference: ' + arm)
        for scene in sorted({i.split('/')[0] for i in ids}):
            directory = reference/arm/scene
            expected = [i for i in ids if i.split('/')[0] == scene]
            cfg = read(directory/'run.json')['config']
            if (not (directory/'summary.json').is_file() or cfg['selected_episode_ids'] != expected
                    or not cfg['starts_validated'] or cfg['excluded_unreachable_episode_ids']
                    or cfg['method']['llm_identity']['digest'] != result['model_digest']):
                raise ValueError('unfinished or unmatched reference: ' + str(directory))
            seen = []
            with (directory/'episodes.jsonl').open() as stream:
                for line in stream:
                    row = json.loads(line)
                    i = row['episode_id']
                    if i not in published or compact(row) != {k: published[i][k] for k in MEASURES}:
                        raise ValueError('archived row differs from the published comparison: ' + i)
                    seen.append(i)
            if seen != expected:
                raise ValueError('wrong reference episode identities: ' + str(directory))
            names.extend(f'{arm}/{scene}/{f}' for f in ('run.json', 'episodes.jsonl'))
    return dict(path=os.path.relpath(reference, output.parent), model_digest=result['model_digest'],
                files={name: sha(reference/name) for name in names})


def expected_config(reference, scene, fingerprint):
    """Derive the new worker lock from the actual three-view config; only cap and source hash may differ."""
    cfg = read(reference/'three_view'/scene/'run.json')['config']
    for owner in ('policy', 'method'):
        search = cfg[owner]['frontier_search']
        lifecycle = cfg[owner]['adaptation']['frontier_lifecycle']
        if (lifecycle != search['lifecycle'] or lifecycle['mode'] != 'three_view'
                or lifecycle.get('view_cap', 3) != 3 or search['views']['max_frames'] != 3):
            raise ValueError('reference is not the measured cumulative three-view policy')
        lifecycle['view_cap'] = search['lifecycle']['view_cap'] = search['views']['max_frames'] = CAP
    cfg['source_sha256'] = fingerprint
    return cfg


def scene_lock(root, reference, scene, fingerprint):
    config = expected_config(reference, scene, fingerprint)
    path = root/'config_locks'/(scene+'.json')
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        freeze_configuration(config, path, development_note='Same previously studied hard-64 starts; two-view cap only.')
    check_frozen_configuration(config, path)
    return path


def checkpoint_rows(dest, ids, lockfile, targets):
    """Only a torn final write is recoverable. Validate the ordered, durable prefix before skipping anything."""
    if not dest.exists():
        return {}
    lock = RunLock(dest/'run.lock')
    try:
        journal = dest/'episodes.jsonl'
        if not (dest/'run.json').is_file():
            if (dest/'summary.json').exists() or (journal.exists() and journal.stat().st_size):
                raise ValueError('unowned results in ' + str(dest))
            if journal.exists():
                journal.unlink()  # crash between exclusive creation of the empty journal and run.json
            return {}
        check_frozen_configuration(read(dest/'run.json')['config'], lockfile, expected_episode_ids=ids)
        repair_tails(dest, pattern='episodes.jsonl')
        rows = {}
        with journal.open() as stream:
            for line in stream:
                row = json.loads(line)
                i, values = row['episode_id'], compact(row)
                if i in rows or i not in targets or values['target'] != targets[i] or row['scene_id'] != dest.name:
                    raise ValueError('foreign or duplicate checkpoint: ' + i)
                search = row['agent_info']['policy']['frontier_search']
                revisions = 0
                for node in search['nodes'].values():
                    previous = []
                    for event in node['history']:
                        names = event['frames']
                        if not (len(previous) < len(names) <= CAP and names[:len(previous)] == previous
                                and len(set(names)) == len({tuple(p) for p in event['poses']}) == len(names)):
                            raise ValueError('invalid two-view submission: ' + i)
                        previous = names
                        revisions += 1
                if revisions + values['service_failures'] != values['calls'] or (values['calls'] and not revisions):
                    raise ValueError('unaccounted or fallback-only VLM requests: ' + i)
                rows[i] = values
        if list(rows) != ids[:len(rows)] or ((dest/'summary.json').exists() and list(rows) != ids):
            raise ValueError('invalid checkpoint prefix or premature scene summary: ' + str(dest))
        return rows
    finally:
        lock.release()


def publish(root, reference, ids, new_rows):
    """No historical simulator, model, scoring replay, or hidden denominator: join the three arms by episode."""
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired_report import describe, paired
    if len(ids) != 64 or set(new_rows) != set(ids):
        raise ValueError('cannot publish before all 64 two-view episodes complete')
    old = read(reference/REFERENCE_RESULTS)['episodes']
    groups = {arm: old[arm] for arm in ('gain008', 'three_view')}
    groups[ARM] = new_rows
    fields = ('episodes', 'successes', 'SR', 'SPL', 'steps', 'calls', 'calls_per_100', 'failures')
    measures = {arm: {k: v for k, v in describe(list(rows.values())).items() if k in fields}
                for arm, rows in groups.items()}
    effects = {arm: paired(groups[arm], new_rows) for arm in old}
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(['episode_id', 'arm', *MEASURES])
    for i in ids:
        for arm, rows in groups.items():
            writer.writerow([i, arm, *(rows[i][k] for k in MEASURES)])
    write_atomically(root/'paired_episodes.csv', out.getvalue().rstrip())
    save(root/'comparison.json', dict(episodes=64, reused=['gain008', 'three_view'], arms=measures,
                                      two_view_minus_reference=effects))
    lines = ['# MP3D hard-64: two-view cap', '', '64 paired hard starts; qwen2.5vl:3b; ground-truth perception.', '',
             '| Arm | Results | Goals / 64 | Success rate | Mean SPL | VLM calls / 100 actions | Failed / attempted |',
             '|---|---|---:|---:|---:|---:|---:|']
    for arm, s in measures.items():
        lines.append(f"| {arm} | {'new' if arm == ARM else 'reused'} | {s['successes']} | {s['SR']:.2%} | "
                     f"{s['SPL']:.4f} | {s['calls_per_100']:.2f} | {s['failures']}/{s['calls']} |")
    for arm, v in effects.items():
        lines.append(f"\nTwo-view vs {arm}: {v['wins']} gained, {v['losses']} lost; "
                     f"ΔSR {v['delta_SR']:+.4f}, ΔSPL {v['delta_SPL']:+.4f}.")
    write_atomically(root/'comparison.md', '\n'.join(lines))


if __name__ == '__main__':
    # Use the normal MP3D worker and logger, with the matched-input check before its first episode.
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.run import main
    raise SystemExit(main(sys.argv[2:], frozen_lock=Path(sys.argv[1])))
