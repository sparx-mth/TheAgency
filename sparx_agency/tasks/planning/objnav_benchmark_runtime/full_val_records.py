"""Identity and coverage checks for the ordered, fresh MP3D/HM3D validation arms."""
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.hm3d.dataset import HM3DDataset
from sparx_agency.tasks.planning.objnav_benchmark_runtime.hm3d.protocol import protocol_for as hm_protocol
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.dataset import MP3DDataset
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import protocol_for as mp_protocol
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save

TAGS = ('qwen2.5vl:7b', *rt.TAGS)
ORDER = tuple((ds, tag) for ds in ('mp3d', 'hm3d') for tag in TAGS)
SIZES = {'mp3d': (2195, 11), 'hm3d': (2000, 20)}


class IntegrityError(ValueError):
    """Never retry into a contaminated experiment or advance past it."""


def require(condition, why):
    if not condition:
        raise IntegrityError(why)


def freeze(path, payload):
    if path.exists():
        require(read(path) == payload, f'changed frozen identity: {path}')
    else:
        save(path, payload)


def split_spec(ds):
    home = Path.home() / 'datasets'
    loader, protocol = (MP3DDataset, mp_protocol) if ds == 'mp3d' else (HM3DDataset, hm_protocol)
    data = loader(home / 'objectnav' / ds / 'v1/val', home / 'scene_datasets', protocol('v1').with_split('val'))
    require((len(data.episodes), len(data.scene_counts)) == SIZES[ds], f'incomplete {ds} v1 val')
    return {'targets': {i: e.category for i, e in data.episodes.items()}, 'manifest': data.manifest()}


def arm_name(ds, tag):
    return f'{ORDER.index((ds, tag)) + 1:02d}_{ds}_{tag.replace(":", "_")}'


def worker_pattern(ds):
    return '*/shard_*' if ds == 'mp3d' else '*'


def progress(out, ds):
    return sum(read(p)['done'] for p in out.glob(worker_pattern(ds) + '/progress.json'))


def check_config(cfg, ds, tag, digest, answers):
    m, rec = cfg['method'], cfg['recording']
    identity, llm = m['llm_identity'], m['llm']
    lifecycle = m['adaptation']['frontier_lifecycle']
    require(cfg['protocol']['benchmark'] == ds + '_v1' and cfg['split'] == 'val' and cfg['seed'] == 17,
            f'wrong published split or seed: {ds}')
    require(not cfg['lean_records'] and rec['enabled'] and not rec['video'] and not rec['frames'], 'not full log-only')
    require(cfg['perception'] == 'ground-truth' and not cfg['publishable'] and m['pipeline_variant'] == 'rpt'
            and (lifecycle['mode'], lifecycle['commitment']) == ('anchor', 'rigid'), 'not stable Ideal GT ZSON')
    require(m['frontier_search']['model'] == llm['model'] == llm['reasoning_model'] == tag
            and llm['base_url'] == rt.URL and set(identity['models']) == {tag}
            and identity['digest'] == identity['models'][tag]['digest'] == digest, f'wrong VLM: {tag}')
    require(llm['num_ctx'] == 4096 and llm['max_tokens'] == 32 and llm['num_batch'] == 256
            and llm['seed'] == 17 and llm['temperature'] == 0 and llm.get('vision_think') == (
                False if tag.startswith('gemma4:') else None), 'changed inference settings')
    require(m['llm_answers']['record'] == str(answers) and not m['llm_answers']['replay'], 'foreign answers')
    placements = {p['component']: p['device'] for p in cfg['gpu_plan']['placements']}
    require(not cfg['gpu_plan']['warnings'] and placements == {'llm': 'gpu', 'habitat': 'gpu', 'yolo': 'cpu'},
            'unsafe GPU plan')


def verify(out, ds, tag, digest, answers, spec, source_hash):
    """Use primary journals (not MP3D merge copies); retain ordinary policy failures in denominators."""
    path = out / 'campaign_summary.json'
    if not path.is_file() or not read(path).get('complete'):
        return None
    summary = read(path)
    total, scenes = SIZES[ds]
    require((summary['episodes'], summary['scenes_with_rows'], summary['dataset_version'], summary['split'],
             summary['scenes_unfinished'], summary['scenes_without_rows']) == (total, scenes, 'v1', 'val', [], []),
            f'inconsistent full-split summary: {path}')
    targets = spec['targets']
    seen, ends = set(), Counter()
    successes = calls = call_errors = 0
    spl = 0.0
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(['episode_id', 'target', 'success', 'spl', 'soft_spl', 'steps', 'termination', 'agent_error',
                     'vlm_calls', 'vlm_failures', 'distance_to_goal_m', 'trajectory_m', 'recording'])
    for journal in sorted(out.glob(worker_pattern(ds) + '/episodes.jsonl')):
        worker = journal.parent
        cfg = read(worker / 'run.json')['config']
        check_config(cfg, ds, tag, digest, answers)
        require(cfg['source_sha256'] == source_hash and cfg['checkpoint_protocol'] == 'artifacts-before-score/v1'
                and cfg['starts_validated'] and not cfg['excluded_unreachable_episode_ids'], f'wrong worker: {worker}')
        with journal.open() as stream:
            for line in stream:
                row = json.loads(line)
                eid, scene = row['episode_id'], row['scene_id']
                require(eid not in seen and targets.get(eid) == row['target_category'] and eid.split('/')[0] == scene
                        and row['benchmark'] == ds + '_v1' and row['split'] == 'val' and row['agent'] == cfg['method']['method'],
                        f'duplicate or foreign row: {journal} {eid}')
                seen.add(eid)
                folder = worker / 'recordings' / hashlib.sha256(eid.encode()).hexdigest()[:12]
                require(all((folder / f).is_file() for f in ('steps.jsonl', 'trajectory.csv', 'metrics.json', 'evaluation.json'))
                        and read(folder / 'evaluation.json')['episode_id'] == eid, f'missing recording: {eid}')
                p = row['agent_info'].get('policy', {})
                asks = p.get('frontier_search', {}).get('calls', 0)
                failures = p.get('exploration_fallback', {}).get('stats', {}).get('frontier_vlm_failures', 0)
                calls += asks
                call_errors += failures
                successes += int(row['success'])
                spl += row['spl']
                ends[row['termination']] += 1
                writer.writerow([eid, targets[eid], int(row['success']), row['spl'], row['soft_spl'], row['steps'],
                                 row['termination'], row['agent_error'], asks, failures, row['distance_to_goal_m'],
                                 row['path_length_m'], str(folder.relative_to(out))])
    overall = summary['overall']
    require(seen == set(targets) and len(seen) == total and calls > 0 and overall['n_episodes'] == total
            and math.isclose(successes / total, overall['success_rate'], abs_tol=1e-10)
            and math.isclose(spl / total, overall['spl'], abs_tol=1e-10), f'coverage or score mismatch: {out}')
    write_atomically(out / 'verified_episodes.csv', table.getvalue().rstrip())
    return dict(model=tag, dataset=ds, episodes=total, successes=successes, sr=overall['success_rate'],
                spl=overall['spl'], soft_spl=overall['soft_spl'], terminations=dict(ends), vlm_calls=calls,
                vlm_failures=call_errors, digest=digest)
