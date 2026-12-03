"""Independent second hard-64: freeze before inference; never choose from newly observed outcomes."""
import argparse
from collections import Counter
import csv
import fcntl
import io
import math
from pathlib import Path
import subprocess

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import hard400_set as survey
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_hard64 as trial
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.single_storey_set import DEFAULT_LEVELS, qualifies, read_levels


ROOT = trial.ROOT.with_name(trial.ROOT.name + '_replication')
ORIGINAL = trial.REPO / trial.rt.MP3D / 'results' / trial.ROOT.name
SOFT = '87e3cf0687f6f6eec2bb920a2ebfdccd3fab926e'
REVISIONS = dict(baseline=trial.BEFORE, rigid=trial.RIGID, soft=SOFT)
RULE = ('From the verified historical val survey: exclude original and earlier tuning starts; require the original '
        'flat-storey, >=3 m, navmesh agreement and branching gates; at least one historical failure or median '
        'SPL <=0.35. Eight per original house, ordered by historical failures, difficulty, then ID.')


def select(pool, levels, original, tuning):
    excluded = set(original) | set(tuning)
    scenes = Counter(i.split('/')[0] for i in original)
    if len(original) != len(set(original)) or len(scenes) != 8 or set(scenes.values()) != {8}:
        raise ValueError('invalid original eight-house cohort')
    eligible = []
    for r in pool:
        i = r['episode']
        if i in excluded or r['scene'] not in scenes or not (r['failures'] or r['historical_median_spl'] <= .35):
            continue
        level = levels[i]
        if (not qualifies(level) or not math.isfinite(r['geodesic_m']) or r['geodesic_m'] < 3 or
                i.split('/')[0] != r['scene'] or r['target'] != level['category']):
            raise ValueError('historical path, scene or target mismatch: ' + i)
        eligible.append(r)
    rows = survey.choose(eligible, size=64, scene_min=8, scene_max=8)
    if Counter(r['scene'] for r in rows) != scenes:
        raise ValueError('cannot balance the houses without relaxing eligibility')
    return rows


def prepare(root: Path) -> dict:
    ref = trial.read(ORIGINAL/'experiment.json')
    probe = trial.read(ORIGINAL/'admission.json')
    with (ORIGINAL/'episodes.csv').open() as f:
        published = [(r['episode_id'], r['target']) for r in csv.DictReader(f)]
    if (published != [(i, ref['targets'][i]) for i in ref['ids']] or ref['ids'] != trial.hard_selection() or
            ref['llm']['model'] != trial.TAG or ref['seed'] != 17 or trial.rt.manifest_sha256(trial.TAG) != ref['manifest']):
        raise ValueError('original cohort or model mismatch')
    fixed = dict(seed=17, sources=ref['sources'], revisions=REVISIONS, manifest=ref['manifest'], llm=ref['llm'],
                 served_digest=probe['model']['digest'], original_csv_sha256=survey.sha(ORIGINAL/'episodes.csv'),
                 selection_rule=RULE)
    path = root/'experiment.json'
    spec: dict
    if path.exists():
        spec = trial.read(path)
        if (any(spec.get(k) != v for k, v in fixed.items()) or trial.read(root/'anchor.json') != trial.PROFILE or
                survey.sha(root/'selection.csv') != spec['selection_sha256']):
            raise ValueError('replication identity changed')
    else:
        if any(p.name != 'study.lock' for p in root.iterdir()):
            raise ValueError('refusing to adopt unowned output')
        levels = read_levels(DEFAULT_LEVELS)
        meta = trial.read(survey.HERE/'sets/hard400_v1.meta.json')
        histories, hashes = survey.historic(trial.REPO/'runs', {r['episode']: r['category'] for r in levels})
        if hashes != meta['historical_journal_sha256'] or survey.sha(DEFAULT_LEVELS) != meta['levels_sha256']:
            raise ValueError('different survey from the original hard-64 screening')
        excluded = set(ref['ids']) | set(meta['excluded_tuning_ids'])
        pool = survey.features(levels, excluded, histories, Path.home()/'datasets')
        rows = select(pool, {r['episode']: r for r in levels}, ref['ids'], meta['excluded_tuning_ids'])
        text = io.StringIO()
        writer = csv.DictWriter(text, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        write_atomically(root/'selection.csv', text.getvalue())
        ids = [r['episode'] for r in rows]
        spec = dict(fixed, ids=ids, targets={r['episode']: r['target'] for r in rows},
                    shards=[ids[i:i+4] for i in range(0, 64, 4)], selection_sha256=survey.sha(root/'selection.csv'),
                    survey_meta_sha256=survey.sha(survey.HERE/'sets/hard400_v1.meta.json'))
        for arm, revision in REVISIONS.items():
            trial.checkout(trial.REPO, root/('src-'+arm), revision)
        trial.save(root/'anchor.json', trial.PROFILE)
        trial.save(path, spec)
    with (root/'selection.csv').open() as f:
        selected = [(r['episode'], r['target']) for r in csv.DictReader(f)]
    ids = spec['ids']
    if (not isinstance(ids, list) or selected != [(i, spec['targets'][i]) for i in ids] or len(ids) != len(set(ids)) or len(ids) != 64 or
            set(ids) & set(ref['ids']) or Counter(i.split('/')[0] for i in ids) != Counter(i.split('/')[0] for i in ref['ids']) or
            spec['shards'] != [ids[i:i+4] for i in range(0, 64, 4)]):
        raise ValueError('unpaired, overlapping or re-ordered selection')
    for arm, revision in REVISIONS.items():
        src = root/('src-'+arm)
        if (subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=src, text=True).strip() != revision or
                trial.source_fingerprint(src/'sparx_agency') != ref['sources'][arm]):
            raise ValueError('must use the identical original Python sources: ' + arm)
    return spec


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    dest = args.root.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        experiment = prepare(dest)
        print(f"Frozen {len(experiment['ids'])} distinct additional starts at {dest}", flush=True)
        if not args.prepare_only:
            trial.evaluate(dest, experiment)

