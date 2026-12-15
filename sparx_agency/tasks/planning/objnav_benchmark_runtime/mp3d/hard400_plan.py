"""Frozen inputs and work allocation for the four-model MP3D hard-set experiment."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired import BASELINE
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_set import MODELS, SIZE, sha
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save

CANDIDATE = '26f19d1d2a23a8154d63ab5ba5ba1dedccea984c'
ARMS = ('baseline', 'gain008')
SEED = 17
PROFILE = 'policy_frontier_gain_008.json'
REPO = Path(__file__).resolve().parents[5]
DEFAULT_ROOT = REPO/'runs/mp3d_hard400_gain008_20261130'


def key(tag):
    if tag not in MODELS:
        raise ValueError(f'unknown model {tag}')
    return tag.replace(':', '_')


def allocate(ids, chunk=12):
    """Four common canary starts count toward 400. Each later shard has one scene and identical order for both policies."""
    h = lambda s: hashlib.sha256(f'hard400/{SEED}/{s}'.encode()).digest()
    per_scene = defaultdict(list)
    ids = list(ids)
    if not ids or chunk < 1:
        raise ValueError('empty cohort or invalid shard size')
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate episode')
    for i in sorted(ids, key=h):
        per_scene[i.split('/')[0]].append(i)
    scenes = sorted(per_scene, key=h)
    jobs = []
    for scene in scenes[:4]:
        jobs.append(dict(scene=scene, shard='shard_000', wave='canary', ids=[per_scene[scene].pop(0)]))
    for wave in range(4):
        slices = {s:v[len(v)*wave//4:len(v)*(wave+1)//4] for s,v in per_scene.items()}
        for j in range(0, max(map(len,slices.values())), chunk):
            for scene in scenes:
                batch = slices[scene][j:j+chunk]
                if batch:
                    jobs.append(dict(scene=scene, shard=f'shard_{wave+1}{j//chunk:02}', wave=f'quarter{wave+1}', ids=batch))
    return jobs


def checkout(repo, path, revision):
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as tmp:
            clone = Path(tmp)/'snapshot'
            subprocess.run(['git', 'clone', '--local', '--no-checkout', '-q', str(repo), str(clone)], check=True)
            for args in (['sparse-checkout','set','sparx_agency'], ['checkout','-q','--detach',revision]):
                subprocess.run(['git', *args], cwd=clone, check=True)
            clone.rename(path)
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip() != revision:
        raise ValueError(f'wrong frozen revision: {path}')


def check(root, manifest):
    for rel, digest in manifest['files'].items():
        if sha(root/rel) != digest:
            raise ValueError(f'changed experiment input: {rel}')
    for arm, head in manifest['revisions'].items():
        src = root/('src-'+arm)
        if (subprocess.check_output(['git','rev-parse','HEAD'], cwd=src, text=True).strip() != head or
                subprocess.check_output(['git','status','--porcelain','--untracked-files=normal'], cwd=src)):
            raise ValueError(f'policy snapshot changed: {src}')
    if read(root/'gain008.json') != {'frontier_lifecycle': {'mode':'upgrade','score_gain':.08}}:
        raise ValueError('active profile is not the requested .08-only treatment')
    ids = read(root/'ids.json')
    if len(ids) != SIZE or len(set(ids)) != SIZE or allocate(ids) != manifest['shards']:
        raise ValueError('invalid frozen hard-400 plan')


def prepare(root):
    root.mkdir(exist_ok=True, parents=True)
    if (root/'experiment.json').exists():
        manifest = read(root/'experiment.json'); check(root, manifest); return manifest
    if (root/'arms').exists():
        raise ValueError('unowned experiment output')
    revisions = dict(baseline=BASELINE, gain008=CANDIDATE)
    for arm, head in revisions.items():
        checkout(REPO, root/('src-'+arm), head)
    checkout(REPO, root/'controller', CANDIDATE)
    mp = REPO/rt.MP3D
    files = {}
    # Freeze the uncommitted experiment tooling separately: never overlay the two evaluated checkouts.
    for f in sorted(mp.glob('hard400_*.py')):
        dest = Path('controller')/rt.MP3D/f.name
        shutil.copyfile(f,root/dest); files[str(dest)] = sha(root/dest)
    for source, dest in [(mp/'sets/hard400_v1.json','ids.json'), (mp/'sets/hard400_v1.csv','selection.csv'),
                         (mp/'sets/hard400_v1.meta.json','selection.meta.json'),
                         (root/'src-gain008'/rt.MP3D/'sets'/PROFILE,'gain008.json')]:
        shutil.copyfile(source,root/dest); files[dest] = sha(root/dest)
    ids = read(root/'ids.json')
    with (root/'selection.csv').open() as f:
        targets = {r['episode']: r['target'] for r in csv.DictReader(f)}
    if sorted(targets) != sorted(ids) or set(ids) & set(read(root/'selection.meta.json')['excluded_tuning_ids']):
        raise ValueError('mismatched/non-disjoint selection')
    manifest = dict(version=1, seed=SEED, n=SIZE, targets=targets, revisions=revisions, files=files,
                    model_manifests={tag:rt.manifest_sha256(tag) for tag in MODELS}, shards=allocate(ids),
                    cohorts='GT target/stair perception and masks; 500 native actions; real VLM only, no answer replay',
                    checkpoint='episode journal + decision traces; atomic per-episode audit and per-model paired summary')
    check(root, manifest); save(root/'experiment.json', manifest)
    return manifest


def folder(root, tag, arm, shard):
    return root/'arms'/key(tag)/arm/shard['scene']/shard['shard']

