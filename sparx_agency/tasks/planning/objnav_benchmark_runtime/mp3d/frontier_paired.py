"""Run the 64-start real-VLM frontier ablation on the MP3D workstation (no answer replay).

Usage: python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired RUN_DIR
The first invocation freezes both source trees. Later invocations use those snapshots and the same IDs.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.single_storey_set import DEFAULT_LEVELS, qualifies, read_levels

BASELINE = '3b3e315adae2b70e5da31060d8bf180b8b8dfb40'
ARMS = ('baseline', 'anchor', 'upgrade')
TAG = 'qwen2.5vl:7b'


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


def freeze(root, repo):
    manifest = root/'experiment.json'
    if manifest.exists():
        return json.loads(manifest.read_text())
    ids = selection(read_levels(DEFAULT_LEVELS))
    candidate = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASELINE, candidate], cwd=repo, check=True)
    changed = {}
    for name in ('baseline', 'candidate'):
        src = root/('src-' + name)
        subprocess.run(['git', 'clone', '--local', '--no-checkout', '-q', str(repo), str(src)], check=True)
        subprocess.run(['git', 'sparse-checkout', 'set', 'sparx_agency'], cwd=src, check=True)
        subprocess.run(['git', 'checkout', '-q', '--detach', BASELINE if name == 'baseline' else candidate], cwd=src, check=True)
        if name == 'candidate':
            paths = subprocess.check_output(['git', 'ls-files', '-mo', '--exclude-standard', '--',
                                             'sparx_agency/core', *(str(rt.MP3D.parent/f) for f in
                                             ('visualization.py', 'floor_panels.py', 'policy_factory.py'))], cwd=repo, text=True)
            for path in sorted(set(paths.splitlines())):
                if path.endswith('.py'):
                    shutil.copyfile(repo/path, src/path)
                    changed[path] = hashlib.sha256((src/path).read_bytes()).hexdigest()
    result = dict(baseline=BASELINE, candidate_head=candidate, candidate_files=changed, episode_ids=ids, seed=17, tag=TAG,
                  levels_sha256=hashlib.sha256(DEFAULT_LEVELS.read_bytes()).hexdigest(),
                  selection='same flat storey, d0 >= 3 m, one draw per geodesic octile per scene',
                  perception='ground-truth (upper bound); segmentation identical across arms')
    (root/'ids.json').write_text(json.dumps(ids, indent=2))
    for mode in ARMS[1:]:
        (root/(mode+'.json')).write_text(json.dumps({'frontier_lifecycle': {'mode': mode}}))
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
    for name in ('baseline', 'candidate'):
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root/('src-'+name), text=True).strip()
        if head != (BASELINE if name == 'baseline' else config.get('candidate_head', BASELINE)):
            raise ValueError('frozen checkout changed: ' + name)
    subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'sparx_agency'], cwd=root/'src-baseline', check=True)
    for path, digest in config['candidate_files'].items():
        if hashlib.sha256((root/'src-candidate'/path).read_bytes()).hexdigest() != digest:
            raise ValueError('frozen implementation changed: ' + path)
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--refinement', help='New arm name; never replaces a primary arm')
    parser.add_argument('--policy-config', type=Path, help='One upgrade-mode lifecycle profile to test')
    args = parser.parse_args()
    run(args.output.resolve(), args.jobs, args.refinement, json.loads(args.policy_config.read_text()) if args.policy_config else None)



