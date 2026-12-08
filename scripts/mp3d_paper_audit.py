"""Audit the full MP3D paper-block arms. A count or a 'complete' flag alone is insufficient."""
import csv
import hashlib
import io
import json
import math
import subprocess
from collections import Counter
from statistics import mean

from sparx_agency.tasks.planning.objnav_benchmark.results_io import EpisodeRecord, write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.full_val_records import require
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.shard_plan import plan_shards
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save

from mp3d_paper_val import ARMS, DIGEST, HISTORY, MODEL, SOURCE, rt

GT_DIR = 'sparx_agency/tasks/planning/objnav_benchmark_runtime/results/zson_weekend_20261203'
FIELDS = ('success', 'spl', 'soft_spl', 'distance_to_goal_m', 'steps', 'trajectory_m', 'termination',
          'agent_error', 'recording')
# Pilot run.json hashes. Hash the fully resolved policy, not just its five-line preset.
POLICY = {'ascent': 'dc62c4694b4529db11882b6989e36f8f00a0640950b73638426ca20a6bf7257b',
          'pigeon': '31dc8ba95880e99e709a76bfbb69ff5569e696d6535e0b28052a413e731b5670'}
DETECTOR = {'ascent': 'e69cb3cde1656da6c0407a017732610c012e712e00e5bdc9d4783e1330aa246e',
            'pigeon': 'a54542ad056e8cec4f74557c7dffe6c410c340191018b9c6862865eeb089b2fa'}
SAM = '6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f'


def canonical(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def unique(table, eid, target, row, targets):
    require(eid not in table and eid in targets and targets[eid] == target, f'duplicate/foreign ID or target: {eid}')
    require(row['success'] in (0, 1) and 0 <= row['spl'] <= row['success'] and 0 <= row['soft_spl'] <= 1,
            f'invalid scores at {eid}')
    require(not row['success'] or row['termination'] == 'stop', f'success without STOP at {eid}')
    table[eid] = dict(row, target=target)


def metrics(table):
    rows = list(table.values())
    distances = [r['distance_to_goal_m'] for r in rows if r['distance_to_goal_m'] is not None]
    require(all(math.isfinite(x) and x >= 0 for x in distances), 'invalid terminal distance')
    return dict(episodes=len(rows), successes=sum(r['success'] for r in rows), sr=mean(r['success'] for r in rows),
                spl=mean(r['spl'] for r in rows), soft_spl=mean(r['soft_spl'] for r in rows),
                dtg=mean(distances) if distances else None, n_dtg=len(distances), steps=mean(r['steps'] for r in rows),
                errors=sum(r['termination'] == 'agent_error' for r in rows),
                terminations=dict(Counter(r['termination'] for r in rows)))


def historical(root, targets):
    def blob(name):
        return subprocess.check_output(['git', '-C', str(root / 'source'), 'show', f'{HISTORY}:{GT_DIR}/{name}'],
                                       text=True)
    baseline, = [v for v in json.loads(blob('results.json'))['arms'] if (v['dataset'], v['model']) == ('mp3d', MODEL)]
    require(baseline['digest'] == DIGEST, 'historical VLM differs from trials')
    table = {}
    for r in csv.DictReader(io.StringIO(blob('episodes.csv'))):
        if (r['dataset'], r['model']) != ('mp3d', MODEL):
            continue
        data = {k: r[k] for k in FIELDS}
        for k in ('success', 'steps'):
            data[k] = int(data[k])
        for k in ('spl', 'soft_spl', 'trajectory_m', 'distance_to_goal_m'):
            data[k] = float(data[k]) if data[k] else None
        unique(table, r['episode_id'], r['target'], data, targets)
    require(table.keys() == targets.keys() and len(table) == 2195, 'GT does not match all 2,195 official starts')
    actual = metrics(table)
    for k in ('episodes', 'successes', 'sr', 'spl', 'soft_spl'):
        require(math.isclose(actual[k], baseline[k], abs_tol=1e-10), f'GT archive disagrees with episode rows: {k}')
    require(actual['terminations'] == baseline['terminations'], 'GT failure accounting mismatch')
    return table


def check_worker(cfg, arm, exp, spec, scene):
    m, files = cfg['method'], spec['manifest']['files']
    require(cfg['source_sha256'] == exp['source_sha256'] and canonical(cfg['policy']) == POLICY[arm],
            f'changed source or resolved {arm} policy')
    require(cfg['protocol_id'] == exp['protocol'] and cfg['seed'] == 17 and cfg['split'] == 'val'
            and cfg['starts_validated'] and not cfg['excluded_unreachable_episode_ids'], 'protocol or selection drift')
    require(cfg['dataset']['selected_scenes'] == [scene] and cfg['dataset']['scene_assets_hashed']
            and all(f in files for f in cfg['dataset']['files']), f'changed dataset assets in {scene}')
    require(cfg['checkpoint_protocol'] == 'artifacts-before-score/v1' and not cfg['lean_records']
            and cfg['recording']['enabled'] and not cfg['recording']['video'] and not cfg['recording']['frames'],
            'not durable full log-only records')
    require(m['pipeline_variant'] == 'rpt' and not m['ground_truth_semantics'] and not m['ground_truth_stairs']
            and not m.get('llm_answers') and m['detector']['metadata']['backend'] == m['target_closing']['method'] == arm
            and m['detector']['metadata']['checkpoint_sha256'] == DETECTOR[arm]
            and m['segmenter']['metadata']['checkpoint_sha256'] == SAM, 'wrong perception, replay, or closing')
    llm, identity = m['llm'], m['llm_identity']
    require(set(identity['models']) == {MODEL} and identity['digest'] == identity['models'][MODEL]['digest'] == DIGEST
            and llm['model'] == llm['reasoning_model'] == m['frontier_search']['model'] == MODEL
            and llm['base_url'] == rt.URL and (llm['num_ctx'], llm['seed'], llm['temperature']) == (8192, 17, 0),
            'VLM mismatch')
    require(not cfg['gpu_plan']['warnings'] and all(p['device'] == 'gpu' for p in cfg['gpu_plan']['placements'])
            and m['segmenter']['device'] == 'cpu', 'service placement drift')


def checkpoint(worker, row, root):
    eid = row['episode_id']
    d = worker / 'recordings' / hashlib.sha256(eid.encode()).hexdigest()[:12]
    meta = read(d / 'episode.json')
    require(read(d / 'metrics.json') == row and read(d / 'evaluation.json')['episode_id'] == eid
            and meta['episode_id'] == eid and meta['target'] == row['target_category'] and meta['video'] is False,
            f'checkpoint mismatch at {eid}')
    require(all((d / f).is_file() for f in ('steps.jsonl', 'trajectory.csv')) and not list(d.glob('*.mp4')),
            f'incomplete or unexpected video recording at {eid}')
    return str(d.relative_to(root))


def verify(root, arm):
    spec, exp = read(root / 'mp3d-v1-val.json'), read(root / 'experiment.json')
    targets, out = spec['targets'], root / arm
    require(arm in ARMS and exp['source'] == SOURCE and exp['model_digest'] == DIGEST, 'unexpected experiment')
    s = read(out / 'campaign_summary.json')
    require(s['complete'] and (s['episodes'], s['scenes_with_rows'], s['scenes_unfinished'], s['scenes_without_rows'])
            == (2195, 11, [], []), f'{arm} is not complete')
    jobs = plan_shards(spec['manifest']['scene_counts'], exp['shard_size'])
    require({j.directory(out) for j in jobs} == {p.parent for p in out.glob('*/shard_*/episodes.jsonl')},
            f'{arm}: missing or extra primary journals')
    table = {}
    for job in jobs:
        worker = job.directory(out)
        run = read(worker / 'run.json')
        cfg = run['config']
        check_worker(cfg, arm, exp, spec, job.scene)
        require(run['finished_utc'] and run['git'] == SOURCE[:8] and run['n_episodes'] == job.episodes,
                f'unfinished or changed worker: {worker}')
        ids = []
        with (worker / 'episodes.jsonl').open() as stream:
            for line in stream:
                r = json.loads(line)
                EpisodeRecord.from_row(r)
                eid = r['episode_id']
                require(r['benchmark'] == 'mp3d_v1' and r['split'] == 'val' and r['scene_id'] == eid.split('/')[0]
                        == job.scene and r['agent'] == cfg['method']['method'], f'foreign record at {eid}')
                row = {k: r[k] for k in ('spl', 'soft_spl', 'steps', 'distance_to_goal_m', 'termination')}
                row.update(success=int(r['success']), agent_error=r['agent_error'] or '', trajectory_m=r['path_length_m'],
                           recording=checkpoint(worker, r, root))
                unique(table, eid, r['target_category'], row, targets)
                ids.append(eid)
        require(ids == cfg['selected_episode_ids'] and len(ids) == job.episodes, f'journal IDs differ: {worker}')
    require(table.keys() == targets.keys() and len(targets) == 2195, f'{arm}: not the official split')
    summary = metrics(table)
    for k, alias in [('sr', 'success_rate'), ('spl', 'spl'), ('soft_spl', 'soft_spl'), ('steps', 'mean_steps')]:
        require(math.isclose(summary[k], s['overall'][alias], abs_tol=1e-9), f'{arm} aggregate differs: {k}')
    save(root / 'support' / arm / 'verified.json', summary)
    return table


def write_pairs(path, arms, targets):
    buf = io.StringIO(newline='')
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(['episode_id', 'target', *(f'{a}_{k}' for a in arms for k in FIELDS)])
    for eid, target in sorted(targets.items()):
        w.writerow([eid, target, *(arms[a][eid][k] for a in arms for k in FIELDS)])
    write_atomically(path, buf.getvalue().rstrip('\n'))
