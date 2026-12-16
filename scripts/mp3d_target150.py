"""Freeze the entry-064 diagnostic selection. Never imports a running agent or starts services."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from scripts import mp3d_conversion_report as report
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import (
    digest, read, require, save)


GROUPS = ('still_failed', 'recovered', 'regression')
N = 50


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def history(root, role, model, protocol, targets):
    """Read either primary shards or scene journals, never their merged duplicates."""
    rows, hashes = {}, {}
    for file in report.primary(root):
        meta = read(file.with_name('run.json'))
        cfg = meta['config']
        require(meta.get('finished_utc') and cfg['starts_validated'] and cfg['seed'] == 17
                and cfg['split'] == 'val' and cfg['method']['llm_identity']['digest'] == model
                and cfg['method']['ground_truth_semantics'] == (role == 'gt')
                and (cfg['protocol'], cfg['evaluation']) == protocol, f'Protocol drift: {file}')
        hashes[str(file.relative_to(root))] = sha(file)
        keys = []
        with file.open() as stream:
            for row in map(json.loads, stream):
                key = row['episode_id']
                require(key not in rows and key.split('/')[0] == row['scene_id']
                        and targets[key] == row['target_category'] and row['split'] == 'val',
                        f'Duplicate or mislabelled {role} {key}')
                require(not row['agent_error'] or (role == 'gt' and not row['success']),
                        f'Unexpected error in {role} {key}')
                keys.append(key)
                rows[key] = dict(folder=str(file.parent), **{k: row[k] for k in
                                 ('success', 'spl', 'steps', 'termination', 'agent_error')})
        require(keys == cfg['selected_episode_ids'], f'Worker selection mismatch: {file}')
    return rows, dict(path=str(root), primary=digest(hashes), files=len(hashes), n=len(rows),
                      wins=sum(r['success'] for r in rows.values()), spl=mean(r['spl'] for r in rows.values()),
                      errors=[k for k, r in rows.items() if r['agent_error']])


def pools(hist):
    gt, old, fixed, off = (hist[name] for name in ('gt', 'original', 'fixed', 'off'))
    losses = {k for k, r in gt.items() if r['success'] and not old[k]['success']}
    require(losses == fixed.keys() == hist['native'].keys(), 'Not the same original losses')
    return {
        'still_failed': {k for k in losses if not fixed[k]['success'] and not off[k]['success']},
        'recovered': {k for k in losses if fixed[k]['success'] and off[k]['success']},
        'regression': {k for k in old if gt[k]['success'] and old[k]['success'] and not off[k]['success']},
    }


def choose(candidates, targets):
    """Greedily cover targets and scenes, using a seeded hash to break ties."""
    chosen, scenes = {}, Counter()
    for group in GROUPS:
        categories = Counter()
        remaining = set(candidates[group])
        require(len(remaining) >= N and not remaining.intersection(chosen), 'Invalid stratum')
        ranks = {k: digest([17, group, k]) for k in remaining}
        for _ in range(N):
            key = min(remaining, key=lambda k: (categories[targets[k]], scenes[k.split('/')[0]], ranks[k]))
            remaining.remove(key)
            categories[targets[key]] += 1
            scenes[key.split('/')[0]] += 1
            chosen[key] = group
    require(len(chosen) == 150, 'Overlapping or incomplete selection')
    # One worker per scene: schedule the largest scenes first to reduce the tail.
    return dict(sorted(chosen.items(), key=lambda kv: (-scenes[kv[0].split('/')[0]], kv[0])))


def load_panel(root, expected):
    ids, panel = read(root / 'ids.json'), read(root / 'panel.json')
    require(isinstance(ids, list) and len(ids) == len(set(ids)) == 150 and panel.keys() == set(ids)
            and digest(ids) == expected == read(root / 'manifest.json')['selection']
            and digest(panel) == read(root / 'manifest.json')['panel']
            and Counter(x['group'] for x in panel.values()) == {g: N for g in GROUPS}, 'Panel drift')
    return ids, panel


def freeze(cohort, fixed, off, out):
    prov = read(cohort / 'cohort/provenance.json')
    ids_file = cohort / 'cohort/failed_698_ids.txt'
    require(sha(ids_file) == prov['ids_txt_sha256'] and sha(Path(prov['source_ledger']))
            == prov['source_ledger_sha256'], 'Original audit changed')
    roots = dict(gt=Path(prov['ideal_gt_run']), original=Path(prov['old_run']),
                 native=cohort / 'native_cbed01f9/scores', fixed=fixed, off=off)
    cfg = read(next(report.primary(off)).with_name('run.json'))['config']
    targets = report.released_targets(cfg)
    contract = cfg['protocol'], cfg['evaluation']
    hist, sources = {}, {}
    for role, path in roots.items():
        hist[role], sources[role] = history(path.resolve(), role, prov['model_digest'], contract, targets)
    require(len(targets) == 2195 and hist['original'].keys() == hist['gt'].keys() == hist['off'].keys()
            == targets.keys() and len(hist['fixed']) == 698 and hist['fixed'].keys()
            == set(ids_file.read_text().splitlines()), 'Unexpected historical populations')
    candidates = pools(hist)
    selected = choose(candidates, targets)
    ids = list(selected)
    before = report.records(off, ids=set(ids))
    panel = {}
    for key, group in selected.items():
        arm_rows = {}
        for role, records in hist.items():
            if key not in records:
                continue  # native and fixed never ran the original successes
            r = records[key]
            require(not r['agent_error'], f'Error in {role} {key}')
            rec = report.recording(Path(r['folder']), key)
            with (rec / 'trajectory.csv').open() as stream:
                pose = next(csv.DictReader(stream))
            require(int(pose['step']) == 0, f'No reset in {rec}')
            report.check_pose(before[key]['start'], [pose[k] for k in report.POSE_FIELDS])
            arm_rows[role] = {k: r[k] for k in ('success', 'spl', 'steps', 'termination')}
        panel[key] = dict(group=group, category=targets[key], history=arm_rows, off=before[key])
    manifest = dict(selection=digest(ids), panel=digest(panel), sources=sources, model=prov['model_digest'],
                    pools={g: len(pool) for g, pool in candidates.items()}, seed=17,
                    groups=Counter(selected.values()), scenes=Counter(k.split('/')[0] for k in ids),
                    targets=Counter(targets[k] for k in ids), held_out_claim=False)
    out.mkdir(exist_ok=False)
    for name, obj in [('ids', ids), ('panel', panel), ('manifest', manifest)]:
        save(out / (name + '.json'), obj)
    load_panel(out, manifest['selection'])
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('cohort', 'fixed', 'off', 'out'):
        parser.add_argument(arg, type=Path)
    freeze(**vars(parser.parse_args()))
