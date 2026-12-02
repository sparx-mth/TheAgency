"""Run the 64-start real-VLM frontier ablation on the MP3D workstation (no answer replay).

Usage: python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired RUN_DIR
The first invocation freezes both source trees. Later invocations use those snapshots and the same IDs.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.single_storey_set import DEFAULT_LEVELS, qualifies, read_levels

BASELINE = '3b3e315adae2b70e5da31060d8bf180b8b8dfb40'
ARMS = ('baseline', 'anchor', 'upgrade')
TAG = 'qwen2.5vl:7b'
THREE_VIEW_ARMS = ('gain008', 'three_view')
THREE_VIEW_TAG = 'qwen2.5vl:3b'
HARD_SURVEY = Path(__file__).with_name('sets')/'hard400_v1.csv'


def selection(rows, seed=17):
    scenes = defaultdict(list)
    for r in rows:
        if qualifies(r) and math.isfinite(float(r['geodesic_m'])) and float(r['geodesic_m']) >= 3:
            scenes[r['episode'].split('/')[0]].append((float(r['geodesic_m']), r['episode']))
    if len(scenes) != 8 or min(map(len, scenes.values())) < 8:
        raise ValueError('incomplete flat-storey survey')
    rng, ids = random.Random(seed), []
    for scene, values in sorted(scenes.items()):
        values.sort()
        for j in range(8):
            ids.append(rng.choice(values[len(values)*j//8:len(values)*(j+1)//8])[1])
    return sorted(ids)


def hard_selection(path=HARD_SURVEY):
    """Eight per scene, selected only on historical failures or median SPL <= .35, never on a new arm."""
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_set import choose
    with path.open(newline='') as stream:
        pool = [dict(row, failures=int(row['failures']), difficulty=float(row['difficulty']))
                for row in csv.DictReader(stream)
                if int(row['failures']) > 0 or float(row['historical_median_spl']) <= .35]
    return [r['episode'] for r in choose(pool, size=64, scene_min=8, scene_max=8)]


def freeze(root, repo, *, three_view=False):
    manifest = root/'experiment.json'
    if manifest.exists():
        existing = json.loads(manifest.read_text())
        if ('arm_sources' in existing) != three_view:
            raise ValueError('run directory belongs to another study')
        return existing
    baseline, tag = BASELINE, TAG
    profiles = {a: {'mode': a} for a in ARMS[1:]}
    if three_view:
        from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_plan import CANDIDATE
        baseline, tag = CANDIDATE, THREE_VIEW_TAG
        ids = hard_selection()
        profiles = {'gain008': {'mode': 'upgrade', 'score_gain': .08}, 'three_view': {'mode': 'three_view'}}
    else:
        ids = selection(read_levels(DEFAULT_LEVELS))
    candidate = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    subprocess.run(['git', 'merge-base', '--is-ancestor', baseline, candidate], cwd=repo, check=True)
    changed = {}
    for name in ('baseline', 'candidate'):
        src = root/('src-' + name)
        subprocess.run(['git', 'clone', '--local', '--no-checkout', '-q', str(repo), str(src)], check=True)
        subprocess.run(['git', 'sparse-checkout', 'set', 'sparx_agency'], cwd=src, check=True)
        subprocess.run(['git', 'checkout', '-q', '--detach', baseline if name == 'baseline' else candidate], cwd=src, check=True)
        if name == 'candidate':
            runtime = [str(rt.MP3D.parent)] if three_view else [
                str(rt.MP3D.parent/f) for f in ('visualization.py', 'floor_panels.py', 'policy_factory.py')]
            paths = subprocess.check_output(['git', 'ls-files', '-mo', '--exclude-standard', '--',
                                             'sparx_agency/core', *runtime], cwd=repo, text=True)
            for path in sorted(set(paths.splitlines())):
                if path.endswith('.py'):
                    shutil.copyfile(repo/path, src/path)
                    changed[path] = hashlib.sha256((src/path).read_bytes()).hexdigest()
    result = dict(baseline=baseline, candidate_head=candidate, candidate_files=changed, episode_ids=ids, seed=17, tag=tag,
                  levels_sha256=hashlib.sha256(DEFAULT_LEVELS.read_bytes()).hexdigest(),
                  selection='same flat storey, d0 >= 3 m, one draw per geodesic octile per scene',
                  perception='ground-truth (upper bound); segmentation identical across arms')
    (root/'ids.json').write_text(json.dumps(ids, indent=2))
    for arm, profile in profiles.items():
        (root/(arm+'.json')).write_text(json.dumps({'frontier_lifecycle': profile}))
    if three_view:
        result.update(arm_sources=dict(zip(THREE_VIEW_ARMS, ('baseline', 'candidate'))), profiles=profiles,
                      selection='hard400_v1.csv: any historical failure or median SPL <= .35; eight per scene '
                                'ordered by failure votes, difficulty, then ID',
                      survey_sha256=hashlib.sha256(HARD_SURVEY.read_bytes()).hexdigest())
    manifest.write_text(json.dumps(result, indent=2))
    return result


def completed(root, arm, ids):
    found = []
    for path in sorted((root/arm).glob('*/episodes.jsonl')):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['agent_error']:
                raise ValueError('scored agent error: %s %s' % (arm, row['episode_id']))
            found.append(row['episode_id'])
    return sorted(found) == sorted(ids) and all((root/arm/i.split('/')[0]/'summary.json').is_file() for i in ids)


def check_sources(root, config):
    for name in ('baseline', 'candidate'):
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root/('src-'+name), text=True).strip()
        if head != (config['baseline'] if name == 'baseline' else config.get('candidate_head', config['baseline'])):
            raise ValueError('frozen checkout changed: ' + name)
    subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'sparx_agency'], cwd=root/'src-baseline', check=True)
    for path, digest in config['candidate_files'].items():
        if hashlib.sha256((root/'src-candidate'/path).read_bytes()).hexdigest() != digest:
            raise ValueError('frozen implementation changed: ' + path)


def run(root, jobs, refinement=None, overrides=None):
    root.mkdir(exist_ok=True, parents=True)
    repo = Path(__file__).resolve().parents[5]
    config = freeze(root, repo)
    ids = config['episode_ids']
    arms = ARMS
    if refinement is not None or overrides is not None:
        if (not refinement or not re.fullmatch(r'[a-z][a-z0-9_]*', refinement) or refinement in ARMS
                or overrides is None or set(overrides) != {'frontier_lifecycle'}
                or overrides['frontier_lifecycle'].get('mode') != 'upgrade'):
            raise ValueError('refinement needs a new arm name and an anchored upgrade-only policy configuration')
        cfg = root/(refinement+'.json')
        if cfg.exists() and json.loads(cfg.read_text()) != overrides:
            raise ValueError('cannot change a frozen refinement')
        cfg.write_text(json.dumps(overrides, indent=2))
        arms = (refinement,)
    if json.loads((root/'ids.json').read_text()) != ids:
        raise ValueError('changed paired episode file')
    for arm in ARMS[1:]:
        if json.loads((root/(arm+'.json')).read_text()) != {'frontier_lifecycle': {'mode': arm}}:
            raise ValueError('changed primary arm settings: ' + arm)
    check_sources(root, config)
    if all(completed(root, arm, ids) for arm in arms):
        return
    env = rt.environment(repo, TAG, root/'unused')
    env.pop('LLM_ANSWERS_RECORD')
    home = Path.home()/'datasets'
    module = 'sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.campaign'
    with (root/'ollama.log').open('a') as log, rt.private_server(repo, TAG, env, log):
        digest = rt.tag_digest(TAG)
        probe = rt.warm_admission(repo, TAG, digest, env)
        (root/'admission.json').write_text(json.dumps(probe, indent=2))
        for arm in arms:
            if completed(root, arm, ids):
                continue
            src = root/('src-baseline' if arm == 'baseline' else 'src-candidate')
            child = dict(env, PYTHONPATH=str(src), OBJNAV_REPO=str(src))
            cmd = [rt.HAB, '-m', module, root/arm, '--episodes-dir', home/'objectnav/mp3d/v1/val', '--scenes-dir',
                   home/'scene_datasets', '--episode-ids-file', root/'ids.json', '--jobs', str(min(jobs, probe['admitted_jobs'])),
                   '--resume', '--', '--agent', 'rpt', '--seed', '17', '--record-log-only', '--allow-shared-gpu',
                   '--perception', 'ground-truth', '--validate-starts']
            if arm != 'baseline':
                cmd.extend(['--policy-config', root/(arm+'.json')])
            print('Starting', arm, flush=True)
            subprocess.run(cmd, cwd=src, env=child, check=True)
            if not completed(root, arm, ids):
                raise ValueError('incomplete arm: ' + arm)


def check_frontier_responses(journal):
    """Do not compare a fallback-only episode as though a functioning VLM scored its frontiers."""
    with journal.open() as stream:
        for line in stream:
            row = json.loads(line)
            policy = row['agent_info']['policy']
            calls = policy['frontier_search']['calls']
            failures = policy['exploration_fallback']['stats'].get('frontier_vlm_failures', 0)
            if failures and failures == calls:
                raise RuntimeError(f"{row['episode_id']}: all {calls} VLM requests failed in {journal}")


def run_three_view(root, *, gpu_ollama_port=None):
    """Pair the two policies with one real loopback 3B model, verifying GPU residency when requested."""
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.campaign import scene_command
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired_report import report
    root.mkdir(exist_ok=True, parents=True)
    config = freeze(root, Path(__file__).resolve().parents[5], three_view=True)
    check_sources(root, config)
    ids, tag = config['episode_ids'], config['tag']
    if ids != hard_selection() or json.loads((root/'ids.json').read_text()) != ids or tag != THREE_VIEW_TAG:
        raise ValueError('changed hard-64 cohort or model')
    port = rt.PORT if gpu_ollama_port is None else gpu_ollama_port
    if not 1 <= port <= 65535:
        raise ValueError('invalid loopback Ollama port')
    digest = rt.tag_digest(tag, port=port)
    identity = dict(model=dict(name=tag, digest=digest), server=rt.api('/api/version', port=port))
    service = dict(LLM_BASE_URL=f'http://127.0.0.1:{port}', LLM_MODEL=tag, LLM_BACKEND='ollama',
                   LLM_SEED='17', LLM_TEMPERATURE='0', LLM_NUM_CTX='4096', LLM_MAX_TOKENS='32')
    if gpu_ollama_port is not None:
        if any(m['name'] != tag for m in rt.api('/api/ps', port=port)['models']):
            raise RuntimeError('another model is resident; refusing to evict it')
        service['LLM_NUM_GPU'] = '-1'
        src = root/'src-candidate'
        probe_env = dict(os.environ, PYTHONPATH=str(src), OLLAMA_NUM_PARALLEL='1', **service)
        subprocess.run([sys.executable, '-m', rt.__name__, '--image-probe'], cwd=src, env=probe_env, check=True)
        model = rt.resident_gpu_model(tag, digest, port=port)
        identity['placement'] = dict(backend='gpu', port=port, bytes=model['size'], vram_bytes=model['size_vram'])
    receipt = root/'admission.json'
    if receipt.exists() and json.loads(receipt.read_text()) != identity:
        raise ValueError('private model or server changed on resume')
    write_atomically(receipt, json.dumps(identity, indent=2))
    data = Path.home()/'datasets'
    for scene in sorted({i.split('/')[0] for i in ids}):
        selected = [i for i in ids if i.split('/')[0] == scene]
        for arm in THREE_VIEW_ARMS:
            profile = root/(arm+'.json')
            if json.loads(profile.read_text()) != {'frontier_lifecycle': config['profiles'][arm]} or rt.tag_digest(tag, port=port) != digest:
                raise ValueError('changed treatment or VLM')
            dest = root/arm/scene
            if (dest/'summary.json').exists():
                check_frontier_responses(dest/'episodes.jsonl')
                continue
            src = root/('src-'+config['arm_sources'][arm])
            env = dict(os.environ, PYTHONPATH=str(src), OBJNAV_REPO=str(src), **service)
            for name in ('LLM_ANSWERS_REPLAY', 'LLM_ANSWERS_RECORD'):
                env.pop(name, None)
            extra = ['--seed', '17', '--agent', 'rpt', '--perception', 'ground-truth', '--validate-starts',
                     '--software-render', '--record-log-only', '--policy-config', str(profile)]
            if (dest/'run.json').is_file():
                extra.append('--resume')
            cmd = scene_command(scene, dest, version='v1', episodes_dir=data/'objectnav/mp3d/v1/val',
                                scenes_dir=data/'scene_datasets', episode_ids=selected, extra=extra)
            print(f'{scene}: {arm}, {len(selected)} starts', flush=True)
            subprocess.run(cmd, cwd=src, env=env, check=True)
            check_frontier_responses(dest/'episodes.jsonl')
            if gpu_ollama_port is not None:
                rt.resident_gpu_model(tag, digest, port=port)
    result = report(root, THREE_VIEW_ARMS)
    effect = result['paired']['three_view minus gain008']
    lines = ['# MP3D hard-64: cumulative three-view scoring', '', f'{tag}; 64 matched hard starts; ground-truth perception.',
             '', '| Arm | Successes / 64 | SPL | VLM calls / 100 actions | Failed / attempted calls | Scored IDs with 3 views |',
             '|---|---:|---:|---:|---:|---:|']
    for arm, s in result['arms'].items():
        lines.append(f"| {arm} | {s['successes']} | {s['SPL']:.4f} | {s['calls_per_100']:.2f} | "
                     f"{s['failures']}/{s['calls']} | {s['three_views']}/{s['scored_ids']} |")
    lines.extend(['', f"Paired: {effect['wins']} gained, {effect['losses']} lost. ΔSR {effect['delta_SR']:+.4f}, "
                  f"ΔSPL {effect['delta_SPL']:+.4f}. 95% within-scene bootstrap intervals: "
                  f"{effect['CI95_SR']} and {effect['CI95_SPL']}. Not a full-validation estimate."])
    write_atomically(root/'comparison.md', '\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--refinement', help='New arm name; never replaces a primary arm')
    parser.add_argument('--policy-config', type=Path, help='One upgrade-mode lifecycle profile to test')
    parser.add_argument('--three-view-hard64', action='store_true',
                        help='64 hard starts, previous gain-.08 vs cumulative views; real 3B on private port 11461, software renderer')
    parser.add_argument('--gpu-ollama-port', type=int, help='Hard-64 only: use this explicitly selected loopback Ollama and require full GPU offload')
    args = parser.parse_args()
    if args.three_view_hard64:
        if args.refinement or args.policy_config:
            parser.error('the two hard-64 profiles are fixed')
        run_three_view(args.output.resolve(), gpu_ollama_port=args.gpu_ollama_port)
    else:
        if args.gpu_ollama_port is not None:
            parser.error('--gpu-ollama-port requires --three-view-hard64')
        run(args.output.resolve(), args.jobs, args.refinement, json.loads(args.policy_config.read_text()) if args.policy_config else None)



