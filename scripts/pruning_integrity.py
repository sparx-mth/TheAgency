"""Recovery and pairing checks for the locked MP3D ASCENT run, independent of navigation."""
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from sparx_agency.tasks.planning.objnav_benchmark.results_io import read_episode_rows
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import digest, read, require
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import repair_tails
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import select_episodes
from sparx_agency.tasks.planning.objnav_benchmark_runtime.preset_services import check_ascent_services
from sparx_agency.tasks.mapping.scene_graph.serve.native_mobile_sam import MOBILE_REV
from pruning_recorder_migration import shard_plan


def release_lock(dataset, ids):
    """Keep hashes, not licensed geometry, sensor data or start coordinates, in the export."""
    files = dataset.manifest()['files']
    hashes = {Path(f['path']).name: f['sha256'] for f in files}
    require(len(files) == len(hashes), 'Ambiguous dataset asset names')
    starts = [[i, dataset.episodes[i].category, dataset.episodes[i].start_position,
               dataset.episodes[i].start_rotation_wxyz] for i in ids]
    return dict(files=hashes, ordered_starts_sha256=digest(starts), mobile_sam_revision=MOBILE_REV)


def require_control(cfg, plan, arm, flag):
    """Verify the runtime (not requested flags) and remove only the treatment from a copy."""
    m = cfg['method']
    check_ascent_services(m, m['ascent_perception']['open_threshold'])
    closing = m['ascent_closing']
    require(m['ascent_runtime'] == plan['ascent_runtime'] and cfg['publishable'] and
            cfg['reference_habitat_sim_version_match'] and cfg['runtime']['habitat-sim'] == '0.3.1' and
            m['detector_url'] == m['segmenter_url'] and closing['implementation'] == 'Ascent_Policy.act' and
            closing['verification'] == 'BLIP-2 pretrain ITC' and closing['score_lag'] == 1 and
            closing['controller'] == 'WrappedPointNavResNetPolicy' and closing['handoff'] == '_explore',
            'Native ASCENT runtime or target control changed')
    require(m['segmenter']['metadata'].get('mobile_sam_revision') == MOBILE_REV and
            m['method'] == 'sparx-rpt-vlm-frontiers' and m['local_exploration'] == 'frontier' and
            m['kinematic']['enabled'] and 'Hybrid A*' in m['kinematic']['rule'] and not m['ground_truth_stairs'] and
            closing['match_threshold'] == .15 and
            m['llm']['backend'] == 'ollama' and m['llm']['reasoning_model'] == m['llm']['model'] and
            m['llm']['reasoning_num_ctx'] == 8192 and m['llm']['base_url'] == 'http://127.0.0.1:11461' and
            cfg['split'] == 'val' and cfg['protocol']['dataset_version'] == 'v1' and cfg['protocol']['max_steps'] == 500 and
            cfg['published_split'] and not cfg['recording']['frames'] and not cfg['shuffle'] and
            cfg['published_geodesic_agreement']['accepted'], 'Runtime receipt mismatch: policy/protocol')
    files = {Path(f['path']).name: f.get('sha256') for f in cfg['dataset']['files']}
    scene, = cfg['scenes']
    require(all(files.get(name) and files[name] == plan['release']['files'][name] for name in
                ('val.json.gz', scene+'.json.gz', scene+'.glb', scene+'.navmesh')), 'Scene file drift: '+scene)
    expected = select_episodes(sorted(i for i in plan['targets'] if i.startswith(scene+'/')),
                               shards=cfg['shards'], shard_index=cfg['shard_index'])
    require(list(expected) == cfg['selected_episode_ids'], 'Wrong official shard IDs: '+scene)
    control = deepcopy({k:cfg[k] for k in ('method','policy','protocol','evaluation','kinematics',
                                            'renderer','runtime','agent_converter','recording','seed','source_sha256')})
    for policy in (control['method'], control['policy']):
        for lifecycle in (policy['adaptation']['frontier_lifecycle'], policy['frontier_search']['lifecycle']):
            require(lifecycle.pop(flag) is (arm == 'on'), 'Treatment drift')
    return control


def recover(root, arms, plan):
    """Called under the launch lock, before starting services and with no active writers."""
    for arm in arms:
        dest = root/arm
        seen = set()
        for path in dest.glob('*/shard_*/episodes.jsonl'):
            folder = path.parent
            with (folder/'run.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not (folder/'run.json').exists():
                    require(path.stat().st_size == 0 and not (folder/'summary.json').exists(),
                            f'Journal without frozen metadata: {folder}')
                    path.rename(folder/('empty-before-metadata-%d' % time.time_ns()))
                    continue
                repair_tails(folder, pattern='episodes.jsonl')
                manifest = read(folder/'run.json')
                expected = shard_plan(root,folder,plan,manifest)
                cfg = manifest['config']
                require(cfg['source_sha256'] == expected['source'], 'Source drift')
                selected = cfg['selected_episode_ids']
                n = 0
                for n, row in read_episode_rows(path):
                    require(n <= len(selected) and selected[n-1] == row.episode_id and
                            row.episode_id not in seen and plan['targets'][row.episode_id] == row.target_category,
                            f'Invalid journal: {path}:{n}')
                    require(not row.agent_error and row.termination != 'agent_error',
                            'Agent error, preserve and investigate: '+row.episode_id)
                    seen.add(row.episode_id)
                summary = folder/'summary.json'
                if summary.exists() and not manifest.get('finished_utc'):
                    require(n==len(selected) and read(summary)['overall']['n_episodes']==n,
                            'Interrupted summary disagrees with primary journal')
                    summary.rename(folder/('summary-before-finish-%d.json' % time.time_ns()))
        if arm == 'on' and seen:
            require((root/'off.validated.json').is_file(), 'ON results without OFF validation')
        # The stock shell starts a fresh service log on each try. Keep every attempt.
        for name in ('detector.log', 'segmenter.log', 'preflight.json', 'started_utc.txt'):
            path = dest/name
            if path.exists():
                archive = root/'attempts'/arm
                archive.mkdir(parents=True, exist_ok=True)
                os.replace(path, archive/(str(time.time_ns())+'-'+name))


def verify_trace(rec, row):
    summary = read(rec/'trace_summary.json')
    calls = summary['calls']
    require(calls.get('/blip2itm', 0) >= row.steps and not any(k.startswith(('/detect', '/segment')) for k in calls),
            'Missing native target traffic or obsolete service: '+str(rec))
    require(summary['episode_id'] == row.episode_id and not summary['transport_errors'] and
            sum(summary['actions'].values()) == row.steps and read(rec/'evaluation.json')['episode_id'] == row.episode_id,
            'Incomplete trace: '+str(rec))
    return summary


def checkpoint_counts(root, arms, cache):
    """Count only full newline-terminated records in primary journals, never scene copies."""
    result = {}
    for arm in arms:
        done = set()
        for path in (root/arm).glob('*/shard_*/episodes.jsonl'):
            stat = path.stat()
            key = (stat.st_mtime_ns,stat.st_size)
            if path not in cache or cache[path][0] != key:
                ids = []
                with path.open('rb') as stream:
                    for line in stream:
                        if not line.endswith(b'\n'):
                            break
                        row = json.loads(line)
                        require(not row.get('agent_error') and row['termination'] != 'agent_error',
                                'Agent error, preserve and investigate: '+row['episode_id'])
                        ids.append(row['episode_id'])
                if ids:
                    selected = read(path.parent/'run.json')['config']['selected_episode_ids']
                    require(ids == selected[:len(ids)], 'Journal mismatch: '+str(path))
                cache[path] = (key,ids)
            ids = cache[path][1]
            require(not done.intersection(ids) and len(set(ids)) == len(ids), 'Duplicate journal episodes')
            done.update(ids)
        result[arm] = len(done)
    return result


def bundle_hash(root, paths):
    """Fingerprint all approved publication inputs; check again on publication-only resumes."""
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in paths}

