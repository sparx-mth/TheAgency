"""Prepare | report offline. Only `run --resources-free` can launch the two MP3D arms."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import (
    ARMS, digest, native_snapshot, publish, read, require, save, stats, write_ids)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import source_fingerprint

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
LAUNCHER = HERE.relative_to(REPO) / 'run_benchmark.sh'
DEFAULT_COHORT = REPO / 'runs/mp3d_ascent_loss698/cohort'


def launch_receipts(source: Path):
    runtime = (source / LAUNCHER).parent.parent
    files = [source / LAUNCHER, runtime/'mp3d/benchmark_dispatch.sh', runtime/'benchmark_services.sh',
             runtime/'benchmark_service_args.sh']
    for arm, method in zip(ARMS, ('legacy', 'ascent')):
        preset = runtime/'presets'/(arm+'.json')
        require(read(preset) == {'segmentation': True, 'target_closing': {'method': method}},
                f'{preset}: more than closing differs; not the paired presets')
        files.append(preset)
    return {str(p.relative_to(source)): hashlib.sha256(memoryview(p.read_bytes())).hexdigest() for p in files}


def load_reference(cohort, history=None, population=None):
    prov = read(cohort / 'provenance.json')
    ids = read(cohort / 'episode_ids.json')
    raw = ''.join(i + '\n' for i in ids).encode()
    require(len(ids) == len(set(ids)) == prov['episodes'] == 698 and raw == (cohort / 'failed_698_ids.txt').read_bytes()
            and hashlib.sha256(raw).hexdigest() == prov['ids_txt_sha256'], 'wrong 698-cohort identity')
    with (cohort / 'baseline_failures.csv').open(newline='') as f:
        failures = list(csv.DictReader(f))
    require([r['episode_id'] for r in failures] == ids, 'failure ledger differs from ordered IDs')
    history = history or Path(prov['source_ledger']).parents[1] / 'paired_episodes.csv'
    population = read(population or Path(prov['old_run']).parent / 'mp3d-v1-val.json')
    with history.open(newline='') as f:
        rows = list(csv.DictReader(f))
    old = {}
    for r in rows:
        i = r['episode_id']
        require(i not in old and r['d_ok'] in ('0','1') and not r['d_error'] and
                r['scene'] == i.split('/')[0] and population['targets'][i] == r['target'], f'invalid historical row {i}')
        old[i] = dict(target=r['target'], success=r['d_ok'] == '1', spl=float(r['d_spl']), steps=int(r['d_steps']),
                      wrong_stop=r['last_kind'] == 'target_stop' and r['d_end'] == 'stop' and r['d_ok'] == '0')
    require(len(old) == prov['both_ran'] == 2195 and old.keys() == population['targets'].keys() and
            set(ids) == {r['episode_id'] for r in rows if r['d_ok'] == '0' and r['g_ok'] == '1' and not r['g_error']},
            'history does not reproduce the original matched GT-win/detector-loss cohort')
    for r in failures:
        b = old[r['episode_id']]
        require((r['baseline_ascent_success'], r['ideal_gt_success']) == ('0','1') and r['target'] == b['target'] and
                b['steps'] == int(r['baseline_steps']) and b['spl'] == float(r['baseline_spl']) and
                b['wrong_stop'] == (r['baseline_failure_group'] == 'wrong_stop'), 'historical metrics mismatch')
    return prov, ids, old, failures, population['manifest']


def dev_starts(failures, old, seed):
    """One example of each mechanism, two extra per priority label; match wins by target/scene when possible."""
    def rank(i):
        return digest([seed, i])
    losses = sorted(failures, key=lambda r: rank(r['episode_id']))
    chosen = []
    for key in sorted({r['baseline_failure_group'] for r in losses}):
        chosen.append(next(r['episode_id'] for r in losses if r['baseline_failure_group'] == key))
    for label in ('picture', 'shower', 'seating'):
        chosen.extend([r['episode_id'] for r in losses if r['target'] == label and r['episode_id'] not in chosen][:2])
    wins = {i for i in old if old[i]['success']}
    controls = []
    for i in chosen:
        other = min(wins, key=lambda j: (old[j]['target'] != old[i]['target'], j.split('/')[0] != i.split('/')[0], rank(j)))
        wins.remove(other)
        controls.append(other)
    return sorted(chosen + controls)


def build_plan(cohort, source, selection, history=None, population=None, pre_fix=False):
    """Freeze inputs without starting workers or assuming that both closing arms will run."""
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import MP3D_V1
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.pipeline import FRONTIER_MODEL
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.reference import BLIP_WEIGHTS
    prov, cohort_ids, old, failures, dataset = load_reference(cohort, history, population)
    ids = (dev_starts(failures, old, prov['seed']) if selection == 'dev' else
           list(cohort_ids) if selection == 'cohort' else sorted(old))
    old_cfg = read(next(Path(prov['old_run']).glob('*/shard_*/run.json')))['config']
    m = old_cfg['method']
    require(old_cfg['protocol_id'] == prov['protocol'] and old_cfg['seed'] == prov['seed'] and
            m['llm_identity']['digest'] == prov['model_digest'], 'historical manifest mismatch')
    source = source.resolve()
    require((source / LAUNCHER).is_file(), 'source must be an MP3D benchmark checkout')
    fingerprint = source_fingerprint(source/'sparx_agency')
    if pre_fix:
        reference = read(cohort.parent/'native_cbed01f9/experiment.json')
        require(fingerprint == reference['source_sha256'], '--pre-fix needs the frozen native weights-only source')
    else:
        require((source / LAUNCHER).parent.joinpath('ascent_native/pipeline.py').is_file(),
                'Current trials require the native ASCENT pipeline')
    return dict(selection=selection, source=str(source), source_sha256=fingerprint,
                    launch_receipts=launch_receipts(source), picture_retry=None,
                    native_lock=str((cohort.parent/'native_cbed01f9/run.lock').resolve()),
                    seed=prov['seed'], model=prov['model'] if pre_fix else FRONTIER_MODEL,
                    model_digest=prov['model_digest'] if pre_fix else BLIP_WEIGHTS['blip2_pretrained.pth'], ids=ids,
                    original={i: old[i] for i in ids}, cohort=cohort_ids, cohort_sha256=prov['ids_txt_sha256'],
                    historical_698=stats(old[i] for i in cohort_ids),
                    protocol=old_cfg['protocol'] if pre_fix else asdict(MP3D_V1.with_ascent_runtime()),
                    evaluation=old_cfg['evaluation'], stairs=m['allow_stair_traversal'], multifloor=m['adaptation']['multifloor'],
                    mask_sha256=m['segmenter']['metadata']['checkpoint_sha256'],
                    files={Path(f['path']).name: f['sha256'] for f in dataset['files']})


def prepare(root, cohort, source, selection, history=None, population=None, pre_fix=False):
    manifest = build_plan(cohort, source, selection, history, population, pre_fix)
    root.mkdir(parents=True, exist_ok=False)  # never mix one change's journals with another
    save(root/'trial.json', manifest)
    save(root/'episode_ids.json', manifest['ids'])
    write_ids(root/'original_failed_698_ids.txt', manifest['cohort'])
    save(root/'commands.json', {arm: command(root, source, arm) for arm in ARMS})
    return publish(root)


def command(root, source, arm, *, jobs=1):
    common = ['--clustering-block', 'cognav_cc'] if (source / LAUNCHER).parent.joinpath('ascent_native/pipeline.py').is_file() else []
    return ['bash', str(source / LAUNCHER), '--preset', arm, '--agent', 'rpt', '--jobs', str(jobs),
            '--record-log-only', '--episode-ids-file', str(root/'episode_ids.json'), '--output', str(root/arm),
            '--allow-shared-gpu', *common]


def require_idle_reference(path):
    if path.exists():
        with path.open('rb') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError('native reference is still running; no paired arm started') from exc


def run(root, resources_free, against=None):
    require(resources_free, 'resources are reserved: run requires explicit --resources-free')
    plan = read(root / 'trial.json')
    source = Path(plan['source'])
    env = dict(os.environ, OBJNAV_REPO=str(source), PYTHONPATH=str(source), SPLIT='val', SEED=str(plan['seed']),
               VALIDATE_STARTS='1', EXCLUDE_UNREACHABLE='0', PERCEPTION='service', HF_HUB_OFFLINE='1')
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.pipeline import FRONTIER_MODEL
    require(plan['model'] == FRONTIER_MODEL, 'Historical chat trials are read-only; prepare a new BLIP-2 pair')
    with (root/'pair.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in ARMS:
            summary = publish(root, against)
            if summary['arms'][arm]['state'] == 'complete':
                continue
            require_idle_reference(Path(plan['native_lock']))
            require(source_fingerprint(source/'sparx_agency') == plan['source_sha256'] and
                    launch_receipts(source) == plan['launch_receipts'],
                    'source changed since prepare: use a fresh named trial')
            require(summary['arms'][arm]['state'] != 'errors', 'agent errors: inspect before a fresh trial')
            try:
                subprocess.run(command(root, source, arm), cwd=source, env=env, check=True)
            finally:
                summary = publish(root, against)  # interrupted arms still produce lists, not fabricated zeros
            require(summary['arms'][arm]['state'] == 'complete', f'incomplete/error arm: {arm}')
    return publish(root, against)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest='operation', required=True)
    prep = modes.add_parser('prepare', help='freeze a fresh trial; no service, simulator or inference')
    prep.add_argument('--selection', choices=('dev','cohort','full'), default='dev')
    prep.add_argument('--source', type=Path, default=REPO, help='optional separate frozen native pre-fix checkout')
    prep.add_argument('--pre-fix', action='store_true', help='require original native source and unmodified detector routing')
    prep.add_argument('--cohort', type=Path, default=DEFAULT_COHORT)
    prep.add_argument('--history', type=Path, help='audit paired_episodes.csv (default: beside loss698/)')
    prep.add_argument('--population', type=Path, help='archived mp3d-v1-val.json with per-scene content hashes')
    execute = modes.add_parser('run', help='launch serially, ONLY after the workstation is available')
    execute.add_argument('--resources-free', action='store_true', required=True)
    report = modes.add_parser('report', help='offline, including partial coverage')
    snapshot = modes.add_parser('native-snapshot', help='read-only snapshot of the separate weights-only reference')
    snapshot.add_argument('--native', type=Path, default=DEFAULT_COHORT.parent/'native_cbed01f9')
    snapshot.add_argument('--cohort', type=Path, default=DEFAULT_COHORT)
    for sub in (report, execute):
        sub.add_argument('--against', type=Path, help='also pair ASCENT against a previous identically selected trial')
    for sub in (prep, execute, report, snapshot):
        sub.add_argument('trial', type=Path)
    args = p.parse_args(argv); root = args.trial.resolve()
    if args.operation == 'native-snapshot':
        prov, ids, old, _, _ = load_reference(args.cohort)
        result = native_snapshot(args.native, root, ids, old, prov)
        print(json.dumps({k: v for k, v in result.items() if not k.endswith('_ids')}))
        return
    if args.operation == 'prepare':
        result = prepare(root, args.cohort, args.source, args.selection, args.history, args.population, args.pre_fix)
    elif args.operation == 'run':
        result = run(root, args.resources_free, args.against)
    else:
        result = publish(root, args.against)
    paired = result['ascent_vs_legacy']
    print(json.dumps({'selection': result['selection'], 'selected': result['selected'], 'matched': paired['matched'],
                      'net': paired['net'], 'legacy': paired['before'], 'ascent': paired['after'],
                      'historical_698': result['historical_698'], 'report': str(root/'share/summary.json'),
                      'failed_ids': [str(root/'share'/(a+'_failed_698_ids.txt')) for a in ARMS]}))


if __name__ == '__main__':
    main()
