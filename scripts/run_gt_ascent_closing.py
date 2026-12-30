#!/usr/bin/env python3
"""Ground truth through ASCENT's released closing on the full MP3D v1 val split, unattended.

One arm: GT boxes and masks behind the pinned ASCENT actor (``mp3d/ascent_native/ground_truth.py``), habitat-sim
0.3.1 in ASCENT's own Lab setup, BLIP-2 frontiers, cognav_cc, seed 17. The reference is ``mp3d_gt_blip`` of
``run_gt_validation.py``: same ground truth, frontier scorer and exploration, but our ``legacy`` closing on 0.2.4.

Every finished shard is checked against ``CONTRACT`` and per-episode evidence; one violation stops the campaign.

    python3 scripts/run_gt_ascent_closing.py --root R               # run / resume, then report, commit and push
    python3 scripts/run_gt_ascent_closing.py --root R --report-only # tables from what exists; no git
    echo 4 > R/jobs                                                 # change the worker cap live (0 drains)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_gt_validation import (  # noqa: E402
    ASCENT_ROOT, BLIP_URL, DATASETS, P31, PKG, Gate, alive, dig, fmt, log, metrics, paired, read_cap, scene_counts)

REPO = Path.home() / 'GIT/TheAgency'
BRANCH = 'integration/objectnav-nadav'
NAME = 'mp3d_v1_gt_ascent_closing_20261229'
RUNTIME = Path('sparx_agency/tasks/planning/objnav_benchmark_runtime')
RESULTS = RUNTIME / 'mp3d/results' / NAME
ENTRY = Path('docs/progress/entries/068-mp3d-gt-ascent-closing.md')
B4 = REPO.parent / 'TheAgency.worktrees/copilot-worktree-2026-12-09T07-27-04-b4b4/runs'
EPISODES, SHARD_EPISODES, MAX_ATTEMPTS = 2195, 10, 4
#: Fixed before the full run: the user's "roughly 65 / 30", with about three points of slack.
PASS_SR, PASS_SPL = 0.62, 0.28
CODE = [RUNTIME / p for p in (
    'habitat/env.py', 'ground_truth/perception.py', 'policy_factory.py', 'preset_services.py', 'mp3d/run.py',
    'mp3d/ascent_native/environment.py', 'mp3d/ascent_native/ground_truth.py', 'mp3d/ascent_native/pipeline.py',
    'mp3d/ascent_native/README.md', 'tests/test_ascent_ground_truth.py', 'tests/test_ascent_preset.py')] + [
    Path('sparx_agency/core/planning/object_search/policy.py'), Path('scripts/run_gt_ascent_closing.py'),
    Path('CHANGELOG.md'), Path('LESSONS.md'), Path('docs/progress/ROADMAP.md'), ENTRY]
CONTRACT = {
    'method.ascent_runtime.simulator.version': '0.3.1', 'reference_habitat_sim_version_match': True,
    'starts_validated': True, 'published_geodesic_agreement.accepted': True, 'protocol.navmesh': 'agent',
    'method.target_closing.method': 'ascent', 'method.ascent_closing.implementation': 'Ascent_Policy.act',
    'method.ascent_closing.verification': 'BLIP-2 pretrain ITC',
    'method.ascent_closing.controller': 'WrappedPointNavResNetPolicy',
    'method.ascent_runtime.packages.profile': 'release', 'method.perception': 'ground-truth',
    'method.ground_truth_semantics': True, 'method.detector.metadata.backend': 'ground_truth',
    'method.segmenter.metadata.backend': 'ground_truth', 'method.detector.metadata.detector_config.judge_beyond_range': True,
    'method.ground_truth.min_pixels': 64, 'method.ground_truth.on_object_m': 0.25, 'method.llm.backend': 'blip2',
    'method.frontier_search.lifecycle.partition': 'cognav_cc', 'seed': 17}


def plan(root):
    jobs = []
    for scene, count in scene_counts('mp3d').items():
        shards = math.ceil(count / SHARD_EPISODES)
        jobs.append([dict(scene=scene, shards=shards, index=i, out=root / 'arm' / scene / ('shard_%d' % i))
                     for i in range(shards)])
    return [row[i] for i in range(max(map(len, jobs))) for row in jobs if i < len(row)]  # every scene advances


def command(root, job):
    data = DATASETS['mp3d']
    argv = [str(P31), '-m', PKG + '.mp3d.run', '--version', 'v1', '--split', 'val', '--episodes-dir', str(data['episodes']),
            '--scenes-dir', str(data['scenes']), '--scenes', job['scene'], '--shards', str(job['shards']),
            '--shard-index', str(job['index']), '--output', str(job['out']), '--perception', 'ground-truth',
            '--detector-backend', 'ascent', '--detector-url', BLIP_URL, '--segmentation', '--explorer', 'frontier',
            '--policy-config', str(root / 'source' / RUNTIME / 'presets/ascent.json'), '--seed', '17', '--gpu-device', '0',
            '--allow-shared-gpu', '--validate-starts', '--record-log-only']
    return argv + (['--resume'] if (job['out'] / 'run.json').is_file() else [])


def worker_env(root):
    return dict(ASCENT_ROOT=str(ASCENT_ROOT), PYTHONPATH=str(root / 'source'), PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='0',
                PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HABITAT_SIM_LOG='quiet',
                MAGNUM_LOG='quiet', OMP_NUM_THREADS='1')


def ensure_host(root, state):
    """The pinned ASCENT model host: BLIP-2 and RAM++ are used; its detector and SAM are loaded but never asked."""
    if alive(BLIP_URL + '/health'):
        return
    if state.get('host') is not None and state['host'].poll() is None:
        return  # still loading, or busy
    log('ASCENT host is down: starting it')
    state['host'] = subprocess.Popen(
        [str(P31), '-u', '-m', PKG + '.mp3d.ascent_native.serve', '--port', BLIP_URL.rsplit(':', 1)[1]],
        env=dict(os.environ, **worker_env(root)), stdout=open(root / 'services/ascent_host.log', 'a'), stderr=subprocess.STDOUT)


def read_rows(folder):
    path = folder / 'episodes.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def verify(folder):
    """Every reason this shard is not GT through ASCENT's own closing on a matching 0.3.1 navmesh."""
    config = json.loads((folder / 'run.json').read_text())['config']
    wrong = ['%s=%r' % (k, dig(config, k)) for k, v in CONTRACT.items() if dig(config, k) != v]
    boxes = masks = unjudged = 0
    for row in read_rows(folder):
        closing = dig(row, 'agent_info.policy.target_closing') or {}
        fed = dig(closing, 'trace.ground_truth')
        if row.get('agent_error'):
            continue  # a recorded failure; its last trace may predate the first frame
        if closing.get('method') != 'ascent' or fed is None:
            wrong.append('%s: no ground-truth evidence from the ASCENT actor' % row['episode_id'])
            continue
        boxes, masks = boxes + fed.get('target_boxes', 0) + fed.get('stair_boxes', 0), masks + fed.get('masks', 0)
        unjudged += fed.get('unjudged', 0)
        # ASCENT detects on every frame but the first of a floor; the oracle must have answered all of those.
        if fed.get('frames', 0) < min(row['steps'] - 6, 0.9 * (row['steps'] - 1)):
            wrong.append('%s: ground truth answered %d of %d frames' % (row['episode_id'], fed.get('frames', 0), row['steps']))
    agreement = config.get('published_geodesic_agreement') or {}
    return wrong, 'sim %s | starts %s/%s within 1 mm, worst %.6f m | closing %s | GT boxes %d, masks %d, unjudged %d' % (
        dig(config, 'method.ascent_runtime.simulator.version'), agreement.get('within_1mm'), agreement.get('episodes'),
        agreement.get('max_abs_m', float('nan')), dig(config, 'method.ascent_closing.implementation'), boxes, masks, unjudged)


def all_rows(root):
    return {r['episode_id']: r for f in sorted((root / 'arm').glob('*/shard_*')) for r in read_rows(f)}


def progress(root, running, pending):
    rows = list(all_rows(root).values())
    n = max(len(rows), 1)
    state = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), done=len(rows), total=EPISODES, running=running,
                 pending_shards=pending, sr=round(sum(bool(r['success']) for r in rows) / n, 4),
                 spl=round(sum(r['spl'] for r in rows) / n, 4), agent_errors=sum(bool(r.get('agent_error')) for r in rows))
    (root / 'progress.json').write_text(json.dumps(state, indent=1))


def run(root):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.shard_pool import PoolJob, VramGate, run_pool
    (root / 'services').mkdir(parents=True, exist_ok=True)
    state, attempts_file = {}, root / 'attempts.json'
    attempts = json.loads(attempts_file.read_text()) if attempts_file.is_file() else {}
    while True:
        todo = [j for j in plan(root) if not (j['out'] / 'summary.json').is_file()]
        exhausted = [str(j['out']) for j in todo if attempts.get(str(j['out']), 0) >= MAX_ATTEMPTS]
        if exhausted:
            raise RuntimeError('Shards failed %d times: %s' % (MAX_ATTEMPTS, exhausted))
        if not todo:
            return
        ensure_host(root, state)
        for _ in range(60):
            if alive(BLIP_URL + '/health'):
                break
            time.sleep(10)
        else:
            raise RuntimeError('ASCENT host did not come up; see services/ascent_host.log')
        jobs = []
        for j in todo:
            attempts[str(j['out'])] = attempts.get(str(j['out']), 0) + 1
            jobs.append(PoolJob('%s/shard_%d' % (j['scene'], j['index']), command(root, j),
                                j['out'].parent / ('shard_%d.console.log' % j['index']), worker_env(root), directory=j['out']))
        attempts_file.write_text(json.dumps(attempts, indent=1))
        log('round: %d shards to run' % len(jobs))

        def beat(running, pending):
            ensure_host(root, state)
            progress(root, running, pending)

        def finished(job, code):
            if code == 0:
                wrong, line = verify(job.directory)
                log('%s %s: %s' % ('VERIFIED' if not wrong else 'VIOLATION', job.key, line if not wrong else wrong[:5]))
                if wrong:
                    raise RuntimeError('%s is not the experiment: %s' % (job.key, wrong[:5]))

        codes, unstarted = run_pool(jobs, cap=lambda: read_cap(6, root / 'jobs'), on_exit=finished,
                                    gate=Gate(VramGate(2300, 0.92, spacing_s=30.0), root), heartbeat=beat, heartbeat_s=60.0,
                                    log=log, stall_s=45 * 60.0)
        progress(root, 0, 0)
        if unstarted:
            log('drained with %d shards unstarted; run again to resume' % len(unstarted))
            raise SystemExit(3)
        failed = [k for k, c in codes.items() if c]
        log('round done: %d ok, %d failed %s' % (len(codes) - len(failed), len(failed), failed[:10]))


def references():
    """Other arms on the same episodes. Raw journals of the detector runs exist on this machine only."""
    def number(row):
        return dict(row, success=str(row['success']).lower() in ('1', 'true'), spl=float(row['spl']))
    def journal(*patterns):
        rows = {}
        for pattern in patterns:
            for path in sorted(pattern[0].glob(pattern[1])):
                rows.update({r['episode_id']: r for r in map(json.loads, filter(str.strip, open(path)))})
        return rows
    with open(REPO / RUNTIME / 'mp3d/results/mp3d_v1_gt_validation_20261224/episodes.csv') as stream:
        legacy = {r['episode_id']: number(r) for r in csv.DictReader(stream) if r['arm'] == 'mp3d_gt_blip'}
    hybrid = B4 / 'val2195_hybrid_qwen_blip_20261221'
    found = {'GT, legacy closing, sim 0.2.4 (`mp3d_gt_blip`)': legacy,
             'detector, ASCENT closing, sim 0.3.1, Qwen frontiers (Hybrid, partial)':
                 journal((hybrid, 'val01/*/episodes.jsonl'), (hybrid, 'val02_metrics/*/episodes.jsonl')),
             'detector, ASCENT closing, sim 0.3.1, BLIP-2 frontiers (partial)':
                 journal((B4 / 'val2195_native_blip_20261220', 'val01/*/episodes.jsonl')),
             'detector, custom closing, sim 0.2.4 (pruning OFF)':
                 journal((REPO.parent / 'mp3d-pruning-4390/runs/mp3d_val_ascent_cognav_pruning_4090', 'off/*/shard_*/episodes.jsonl'))}
    return {name: rows for name, rows in found.items() if rows}


def mcnemar(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def share(rows, ids):
    return '%.1f / %.1f' % tuple(100 * sum(float(rows[i][k]) for i in ids) / len(ids) for k in ('success', 'spl'))


def report(root):
    """Write the committed bundle under ``<root>/publish`` and return the summary text."""
    mine, dest = all_rows(root), root / 'publish' / RESULTS
    dest.mkdir(parents=True, exist_ok=True)
    m = metrics(list(mine.values()))
    folders = [f for f in sorted((root / 'arm').glob('*/shard_*')) if read_rows(f)]
    bad = [w for f in folders for w in verify(f)[0]]
    starts = [dig(json.loads((f / 'run.json').read_text()), 'config.published_geodesic_agreement') for f in folders]
    complete = len(mine) == EPISODES and not bad
    passed = m['sr'][0] >= PASS_SR and m['spl'][0] >= PASS_SPL
    verdict = ('INCOMPLETE' if not complete else 'PASS' if passed else 'FAIL')
    lines = ['# MP3D v1 val: ground truth through ASCENT\'s released closing (%s)' % NAME, '',
             '**%s** against the bar fixed before the run (SR >= %.2f and SPL >= %.2f, for "roughly 65 / 30").'
             % (verdict, PASS_SR, PASS_SPL), '',
             '| episodes | SR [95% CI] | SPL [95% CI] | SoftSPL | DTG m | steps | agent errors |', '|---|---|---|---|---|---|---|',
             '| %d of %d | %s | %s | %.3f | %.2f | %.0f | %d |' % (m['n'], EPISODES, fmt(m['sr']), fmt(m['spl']), m['soft_spl'],
                                                                 m['dtg'], m['steps'], m['errors']), '',
             '## Same episodes, other arms (SR / SPL %)', '',
             '| other arm | shared | this run | other | dSR [95% CI] | dSPL [95% CI] | only this won / only other won | McNemar p |',
             '|---|---|---|---|---|---|---|---|']
    refs = references()
    for name, other in refs.items():
        ids = sorted(set(mine) & set(other))
        if not ids:
            continue
        win = sum(bool(mine[i]['success']) and not other[i]['success'] for i in ids)
        lose = sum(bool(other[i]['success']) and not mine[i]['success'] for i in ids)
        dsr, dspl = (paired(mine, other, lambda r, k=k: float(r[k]))[1] for k in ('success', 'spl'))
        lines.append('| %s | %d | %s | %s | %s | %s | %d / %d | %.2g |' % (
            name, len(ids), share(mine, ids), share(other, ids), fmt(dsr), fmt(dspl), win, lose, mcnemar(win, lose)))
    legacy = next(iter(refs.values()))
    lines += ['', 'The legacy arm differs in closing **and** simulator; the detector rows differ in perception (the first one '
              'also in frontier scorer).', '', '## Per category (SR)', '', '| category | n | this run | GT, legacy closing |', '|---|---|---|---|']
    for cat in sorted({r['target_category'] for r in mine.values()}):
        ids = [i for i, r in mine.items() if r['target_category'] == cat and i in legacy]
        lines.append('| %s | %d | %s | %s |' % (cat, len(ids), share(mine, ids).split(' /')[0], share(legacy, ids).split(' /')[0]))
    ends = {}
    for r in mine.values():
        trace = dig(r, 'agent_info.policy.target_closing.trace') or {}
        key = ('error' if r.get('agent_error') else trace.get('stop') or 'exploration ended')
        ends.setdefault(key, [0, 0])[0 if r['success'] else 1] += 1
    lines += ['', '## How episodes ended', '', '| ASCENT gate | successes | failures |', '|---|---|---|']
    lines += ['| %s | %d | %d |' % (k, *v) for k, v in sorted(ends.items(), key=lambda kv: -sum(kv[1]))]
    lines += ['', '## Checked on every shard', '',
              '- %d shards, %d contract violations%s.' % (len(folders), len(bad), ': %s' % bad[:3] if bad else ''),
              '- Starts: %d of %d reproduce the published geodesic within 1 mm; worst %.4f m; every shard accepted.'
              % (sum(s['within_1mm'] for s in starts), sum(s['episodes'] for s in starts), max(s['max_abs_m'] for s in starts)),
              '- Contract: ' + ', '.join('`%s` = `%s`' % kv for kv in CONTRACT.items()) + '.',
              '- Code: `%s` plus `source.diff` beside this file. Raw step logs: `%s/arm` on the machine that ran it.'
              % (subprocess.check_output(['git', '-C', str(root / 'source'), 'rev-parse', '--short', 'HEAD'], text=True).strip(), root), '']
    text = '\n'.join(lines)
    (dest / 'summary.md').write_text(text)
    fields = ['episode_id', 'scene_id', 'target_category', 'success', 'spl', 'soft_spl', 'distance_to_goal_m', 'shortest_path_m',
              'path_length_m', 'steps', 'termination', 'ascent_stop', 'agent_error', 'wall_s']
    with open(dest / 'episodes.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        for key in sorted(mine):
            r = mine[key]
            writer.writerow(dict(r, success=int(bool(r['success'])), ascent_stop=dig(r, 'agent_info.policy.target_closing.trace.stop')))
    shutil.copy(folders[0] / 'run.json', dest / 'run.json')
    shutil.copy(root / 'source.diff', dest / 'source.diff')
    log('report: %s | SR %.4f SPL %.4f on %d episodes' % (verdict, m['sr'][0], m['spl'][0], m['n']))
    return verdict, m


def git(tree, *args, **kwargs):
    return subprocess.run(['git', '-C', str(tree)] + [str(a) for a in args], check=True, text=True, **kwargs)


def publish(root, verdict, m):
    """Commit exactly this experiment's files on BRANCH and push. Never touches other work in the checkout."""
    current = git(REPO, 'rev-parse', '--abbrev-ref', 'HEAD', capture_output=True).stdout.strip()
    untouched = all((REPO / p).is_file() and (REPO / p).read_bytes() == (root / 'source' / p).read_bytes() for p in CODE)
    if current == BRANCH and untouched:
        tree = REPO
    else:
        log('the checkout moved on (%s): publishing from a separate worktree, leaving it alone' % current)
        tree = root / 'publish_tree'
        git(REPO, 'fetch', 'origin', BRANCH)
        git(REPO, 'worktree', 'add', '--detach', tree, 'origin/' + BRANCH)
        git(tree, 'apply', '--3way', root / 'source.diff')
    shutil.copytree(root / 'publish' / RESULTS, tree / RESULTS, dirs_exist_ok=True)
    entry = tree / ENTRY
    text = entry.read_text().replace('**Status:** running', '**Status:** done').replace('- [ ] Full split', '- [x] Full split')
    head, _ = text.split('<!-- result -->')
    entry.write_text(head + '<!-- result -->\n**%s**: SR %.1f%%, SPL %.1f%% on %d of %d episodes. [Full tables](../../../%s/summary.md).\n'
                     % (verdict, 100 * m['sr'][0], 100 * m['spl'][0], m['n'], EPISODES, RESULTS))
    paths = CODE + [RESULTS]
    git(tree, 'add', '--', *paths)
    git(tree, 'commit', '-m', 'exp: run GT perception through ASCENT\'s released closing on full MP3D val\n\n'
        '- Feed simulator boxes and masks to the pinned ASCENT actor in place of D-FINE, GroundingDINO and MobileSAM.\n'
        '- Render MP3D annotations in ASCENT\'s own Habitat 0.3.1 Lab environment without changing RGB, depth or navmesh.\n'
        '- Reject annotation paint past the depth range, which ASCENT would walk to.\n'
        '- Record %s: SR %.1f%%, SPL %.1f%% on %d episodes, with paired comparisons.\n'
        % (verdict, 100 * m['sr'][0], 100 * m['spl'][0], m['n']), '--', *paths)
    git(tree, 'push', 'origin', 'HEAD:' + BRANCH)
    sha = git(tree, 'rev-parse', 'HEAD', capture_output=True).stdout.strip()
    (root / 'PUBLISHED').write_text(sha + '\n')
    log('pushed %s to %s' % (sha, BRANCH))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.report_only:
        report(root)
        return
    run(root)
    verdict, m = report(root)
    if verdict == 'INCOMPLETE':
        raise SystemExit('Refusing to publish an incomplete or unverified split; see publish/')
    publish(root, verdict, m)


if __name__ == '__main__':
    main()
