"""Evaluator-only exports for the corrected ASCENT run. Never give these records to the agent."""
import csv
import io
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sparx_agency.tasks.planning.objnav_benchmark.results_io import EpisodeRecord, write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import (
    arm_scores, compact, digest, native_snapshot, paired, read, recorded_start, require, save, stats, worker_manifest, write_ids)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import recording


def freeze_snapshot(native, snapshot, plan):
    """Use exactly the scored IDs of the immutable 120-start cut, not today's live count."""
    result = read(snapshot/'summary.json')
    exp = read(native/'experiment.json')
    require(result['source'] == exp['source'] and exp['cohort_sha256'] == plan['cohort_sha256'] and
            exp['model_digest'] == plan['model_digest'], 'wrong weights-only source/cohort/model')
    expected = {}
    for name in ('recovered','still_failed','agent_error','pending'):
        ids = (snapshot/(name+'_698_ids.txt')).read_text().splitlines()
        require(len(ids) == len(set(ids)) == result[name] and not expected.keys() & set(ids), 'invalid snapshot buckets')
        expected.update(dict.fromkeys(ids, name))
    require(expected.keys() == set(plan['ids']), 'snapshot does not partition the frozen 698')
    wanted = {i for i, state in expected.items() if state in ('recovered','still_failed')}
    rows = {}
    for journal in sorted((native/'scores').glob('*/shard_*/episodes.jsonl')):
        manifest = worker_manifest(journal.parent)
        if manifest is None:
            continue
        cfg = manifest['config']
        require(cfg['source_sha256'] == exp['source_sha256'] and cfg['seed'] == plan['seed'] and
                cfg['protocol'] == plan['protocol'] and cfg['method']['llm_identity']['digest'] == plan['model_digest'],
                f'{journal}: wrong weights-only manifest')
        with journal.open('rb') as f:
            for line in f:
                if not line.endswith(b'\n'):
                    break  # concurrent, not committed
                raw = json.loads(line); i = raw['episode_id']
                if i not in wanted:
                    continue
                r = EpisodeRecord.from_row(raw)
                require(i not in rows and i in cfg['selected_episode_ids'] and r.scene_id == i.split('/')[0] and
                        r.target_category == plan['original'][i]['target'] and not r.agent_error and
                        r.success == (expected[i] == 'recovered'), f'{journal}: snapshot row mismatch {i}')
                rows[i] = dict(compact(r), start=recorded_start(journal.parent, i, r.scene_id, r.target_category))
    require(rows.keys() == wanted and stats(rows.values()) == result['after'], 'could not reconstruct weights-only snapshot')
    return {'snapshot_utc': result['snapshot_utc'], 'source': exp['source'], 'rows': rows}


def publish_progress(root, plan, counts, phase, **fields):
    failed = [i for i in plan['ids'] if counts.get(i, {}).get('success') is False]
    errors = [i for i, r in counts.items() if 'error' in r]
    pending = len(plan['ids']) - len(counts)
    write_ids(root/'still_failed_ids.txt', failed)
    status = dict(phase=phase, utc=datetime.now(timezone.utc).isoformat(), total=len(plan['ids']),
                  completed=len(counts), scored=len(counts)-len(errors), successes=len(counts)-len(errors)-len(failed),
                  failures=len(failed), error_ids=errors, pending=pending,
                  metrics=stats(r for r in counts.values() if 'error' not in r), **fields)
    save(root/'status.json', status)
    return status


def verify_trace(directory, i, r):
    """Stream one recording, checking the detailed ASCENT trace and ACTUAL terminal action."""
    last = None
    stages = Counter()
    with (recording(directory, i)/'steps.jsonl').open('rb') as f:
        for index, line in enumerate(f):
            step = json.loads(line)
            require(step['step'] == index, f'{i}: gap in action trace')
            closing = step['method']['target_closing']
            trace = closing['trace']
            require(closing['method'] == 'ascent' and trace.get('step') == index, f'{i}: missing corrected closing trace')
            for box in trace.get('boxes', []):
                stages[box.get('drop') or box['admission']] += 1
            if isinstance(trace.get('verification'), dict):
                stages['verifier_' + trace['verification']['result']] += 1
            if 'route' in trace:
                stages[trace['route']] += 1
            last = step
    require(last is not None and last['step'] + 1 == r['steps'], f'{i}: score/recording length mismatch')
    cmd = last['command']['info']; stopped = last['decision']['action'] == 'STOP'
    require(stopped == (r['termination'] == 'stop'), f'{i}: STOP/termination mismatch')
    target_stop = stopped and cmd.get('kind') == 'target_stop'
    require((target_stop and not r['success']) == r['wrong_stop'], f'{i}: target STOP owner mismatch')
    if target_stop:
        require(cmd.get('track_id') is not None and cmd.get('gate') in ('close_range','forward_stall'),
                f'{i}: unbound target STOP')
    return {'last_action': last['decision']['action'], 'last_kind': cmd.get('kind'), 'stage_counts': dict(stages)}


def final_results(root, out, plan):
    rows = arm_scores(root, plan, 'ascent', {}, final=True)
    ids, original = plan['ids'], plan['original']
    require(len(rows) == len(set(ids)) == 698 and all(i in rows and 'error' not in rows[i] for i in ids),
            'no final report/commit with missing, duplicate, or agent-error episodes')
    cfg = read(root/'ascent/campaign_summary.json')
    measured = stats(rows.values()); aggregate = cfg['overall']
    require(cfg['episodes'] == 698 and not cfg['scenes_without_rows'] and not cfg['scenes_unfinished'] and
            all(math.isclose(measured[k], aggregate[v], abs_tol=1e-8) for k,v in
                [('SR','success_rate'),('SPL','spl'),('mean_steps','mean_steps')]), 'campaign aggregate disagrees with journals')
    native = read(root/'weights_only_snapshot.json')
    require(digest(native) == plan['snapshot_digest'], 'changed weights-only snapshot')
    delta = paired(native['rows'], rows, ids)
    ref = Path(plan['native']); final_cut = root/'native-final-cut'
    if not final_cut.exists():
        native_snapshot(ref, final_cut, ids, original, read(ref.parent/'cohort/provenance.json'))
    full = freeze_snapshot(ref, final_cut, plan)
    require(read(final_cut/'summary.json')['pending'] == 0, 'full native comparison is not final')
    full_delta = paired(full['rows'], rows, ids)
    failed = [i for i in ids if not rows[i]['success']]
    summary = dict(cohort_size=698, successes=698-len(failed), failures=len(failed), agent_errors=0,
                   corrected=measured, vs_original=paired(original, rows, ids), vs_weights_only_snapshot=delta,
                   vs_finished_weights_only=full_delta,
                   snapshot_utc=native['snapshot_utc'], outside_snapshot=698-delta['matched'],
                   cohort_sha256=plan['cohort_sha256'], policy_base=plan['base'], source_sha256=plan['source_sha256'],
                   protocol=plan['protocol'], detector=plan['detector_receipt'], model_digest=plan['model_digest'],
                   seed=plan['seed'], allow_stair_traversal=plan['stairs'])
    buf = io.StringIO(); table = csv.writer(buf, lineterminator='\n'); stages = {}
    table.writerow(['episode_id','category','success','spl','steps','target_stop_outside_zone','dtg_m','last_action','last_kind',
                    'original_success','original_spl','original_steps','original_wrong_stop','weights_only_success',
                    'weights_only_spl','weights_only_steps','weights_only_wrong_stop','finished_native_success',
                    'finished_native_spl','finished_native_steps','finished_native_wrong_stop'])
    for i in ids:
        r, b, w = rows[i], original[i], native['rows'].get(i, {})
        directory = root/'ascent'/i.split('/')[0]; rec = recording(directory, i)
        metrics, evaluator = read(rec/'metrics.json'), read(rec/'evaluation.json')
        require(evaluator['episode_id'] == metrics['episode_id'] == i and evaluator['success_distance_m'] == plan['protocol']['success_distance_m']
                and (metrics['success'], metrics['spl'], metrics['steps']) == (r['success'], r['spl'], r['steps']),
                f'{i}: durable artifacts disagree with scored journal')
        t = verify_trace(directory, i, r); stages[i] = t['stage_counts']
        table.writerow([i,b['target'],int(r['success']),r['spl'],r['steps'],int(r['wrong_stop']),r['dtg'],
                        t['last_action'],t['last_kind'], int(b['success']),b['spl'],b['steps'],int(b['wrong_stop']),
                        *(w.get(k) for k in ('success','spl','steps','wrong_stop')),
                        *(full['rows'].get(i,{}).get(k) for k in ('success','spl','steps','wrong_stop'))])
    out.mkdir(parents=True, exist_ok=True)
    write_ids(out/'still_failed_ids.txt', failed)
    write_atomically(out/'episodes.csv', buf.getvalue().rstrip('\n'))
    save(out/'stage_counts.json', stages); save(out/'summary.json', summary)
    before = summary['vs_original']['before']
    write_atomically(out/'README.md', '\n'.join([
        '# MP3D: corrected ASCENT on the 698 original paired losses', '',
        'Conditional cohort only: same 698 official starts where Ideal GT won and the original detector lost.', '',
        '| Arm | N | SR | SPL | Out-of-zone target STOPs | Mean steps |', '|---|---:|---:|---:|---:|---:|',
        *(f"| {label} | {m['n']} | {m['SR']:.4f} | {m['SPL']:.4f} | {m['target_stops_outside_zone']} | {m['mean_steps']:.2f} |"
          for label, m in [('Original',before),('Corrected',measured),('Weights-only snapshot',delta['before']),
                           ('Corrected on those snapshot IDs',delta['after']),('Finished weights-only',full_delta['before']),
                           ('Corrected on matched finished native IDs',full_delta['after'])]), '',
        f"Corrected: {698-len(failed)} successes, {len(failed)} failures, 0 agent errors. "
        f"Vs original: +{summary['vs_original']['net']}. Vs snapshot: {delta['gained']} gained − {delta['lost']} lost = {delta['net']:+d} on {delta['matched']} matched starts.",
        f"Vs finished native: {full_delta['gained']} gained − {full_delta['lost']} lost = {full_delta['net']:+d} on {full_delta['matched']} matched starts.", '',
        '[Still-failed IDs](still_failed_ids.txt) · [every episode](episodes.csv) · [stage counts](stage_counts.json) · [complete comparisons and receipts](summary.json).',
        'Blank snapshot cells mean unscored in that snapshot, not failures. Raw decision traces stay in the isolated run directory.']))
    return summary, rows
