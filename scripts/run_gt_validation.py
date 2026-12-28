#!/usr/bin/env python3
"""GT validation of the current RPT* method on the full MP3D and HM3D v1 val splits, unattended.

Four arms, all ``--agent rpt --perception ground-truth`` with cognav_cc frontier clustering and seed 17:

* ``*_gt_blip``: GT boxes and masks, frontiers scored by the ASCENT preset's BLIP-2 ITC (the current algorithm
  with only perception replaced).
* ``*_gt_vlm``: GT only -- no BLIP, no detector; frontiers scored by Qwen3-VL 8B on a dedicated Ollama.

Every (arm, scene, shard) runs from ONE pool behind one VRAM gate, so the arms share the card instead of four
campaigns racing for it. Both datasets run on habitat-sim 0.2.4, the baselines' simulator: the ASCENT
environment's 0.3.1 recomputes navmeshes that fail the published-geodesic start check on MP3D and HM3D. The code
runs from the frozen snapshot ``<root>/source``, so neither this checkout nor a commit is needed while it runs.

    python3 run_gt_validation.py --root R                  # run / resume every arm, then aggregate and publish
    python3 run_gt_validation.py --root R --finish-only    # aggregate and publish what exists
    echo 6 > R/jobs                                        # change the worker cap live (0 drains)
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT_DEFAULT = Path.home() / 'GIT/TheAgency/runs/gt_validation_20261224'
DATA = Path.home() / 'datasets'
P31 = Path.home() / 'GIT/TheAgency.worktrees/copilot-worktree-2026-12-09T07-27-04-b4b4/runs/ascent_pair698_iP4NiP/env/bin/python'
P24 = Path.home() / 'miniconda3/envs/objnav-habitat/bin/python'
ASCENT_ROOT = Path.home() / 'GIT/TheAgency.worktrees/copilot-worktree-2026-12-09T07-27-04-b4b4/runs/val2195_native_blip_20261220/reference'
OLLAMA = Path.home() / 'models/objnav/runtimes/ollama-0.40.18/bin/ollama'
BLIP_URL = 'http://127.0.0.1:18093'
LLM_URL = 'http://127.0.0.1:11580'
PKG = 'sparx_agency.tasks.planning.objnav_benchmark_runtime'
COMMON = ['--version', 'v1', '--split', 'val', '--seed', '17', '--gpu-device', '0', '--agent', 'rpt',
          '--perception', 'ground-truth', '--clustering-block', 'cognav_cc', '--explorer', 'frontier', '--lean',
          '--allow-shared-gpu', '--validate-starts']
LLM_ENV = dict(LLM_BACKEND='ollama', LLM_BASE_URL=LLM_URL, LLM_MODEL='qwen3-vl:8b-instruct', LLM_NUM_CTX='8192',
               LLM_SEED='17', LLM_TEMPERATURE='0', LLM_MAX_TOKENS='32', LLM_TIMEOUT_S='120', LLM_NUM_BATCH='256',
               LLM_KEEP_ALIVE='24h', LLM_EXCLUSIVE='0')
BLIP_FLAGS = ['--frontier-scorer', 'blip2', '--frontier-blip-url', BLIP_URL]
DATASETS = {'mp3d': dict(python=P24, episodes=DATA / 'objectnav/mp3d/v1/val', scenes=DATA / 'scene_datasets'),
            'hm3d': dict(python=P24, episodes=DATA / 'objectnav/hm3d/v1/val', scenes=DATA / 'scene_datasets')}
ARMS = {'mp3d_gt_blip': ('mp3d', BLIP_FLAGS, {}), 'mp3d_gt_vlm': ('mp3d', [], LLM_ENV),
        'hm3d_gt_blip': ('hm3d', BLIP_FLAGS, {}), 'hm3d_gt_vlm': ('hm3d', [], LLM_ENV)}
SHARD_EPISODES = 10
MAX_ATTEMPTS = 4
RUNTIME = Path(__file__).resolve().parents[1] / 'sparx_agency/tasks/planning/objnav_benchmark_runtime'
BASELINES = {'mp3d': RUNTIME / 'mp3d/results/mp3d_v1_gt_3b_vs_14b_stage1_qwen2_5_3b-instruct/episodes.csv',
             'hm3d': RUNTIME / 'hm3d/results/hm3d_v1_gt_3b_vs_14b_stage1_qwen2_5_3b-instruct/episodes.csv'}
RESULT_NAME = 'gt_validation_20261224'
WORKTREE = Path.home() / 'GIT/TheAgency/.claude/worktrees/algorithm-gt-validation-mp3d-hm3d-9b55ff'
BRANCH = 'claude/algorithm-gt-validation-mp3d-hm3d-9b55ff'


def read_cap(default, path):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.shard_pool import read_cap as read
    return read(default, path)


def log(message):
    print(time.strftime('[%Y-%m-%d %H:%M:%S] ') + message, flush=True)


def scene_counts(dataset):
    """``{scene argument: episode count}`` of the published split."""
    content = DATASETS[dataset]['episodes'] / 'content'
    if dataset == 'mp3d':
        names = {p.name.split('.')[0]: p.name.split('.')[0] for p in content.glob('*.json.gz')}
    else:
        names = {d.name: d.name.split('-', 1)[1] for d in (DATA / 'scene_datasets/hm3d/val').iterdir() if d.is_dir()
                 and (content / (d.name.split('-', 1)[1] + '.json.gz')).is_file()}
    counts = {}
    for scene, stem in sorted(names.items()):
        with gzip.open(content / (stem + '.json.gz'), 'rt') as stream:
            counts[scene] = len(json.load(stream)['episodes'])
    return counts


def plan(root):
    """Every shard of every arm, interleaved across arms so all four advance together."""
    per_arm = []
    for arm, (dataset, flags, env) in ARMS.items():
        jobs = []
        for scene, count in scene_counts(dataset).items():
            shards = math.ceil(count / SHARD_EPISODES)
            for index in range(shards):
                jobs.append(dict(arm=arm, dataset=dataset, scene=scene, shards=shards, index=index, flags=flags,
                                 env=env, out=root / arm / scene / ('shard_%d' % index)))
        per_arm.append(jobs)
    order = []
    for row in range(max(len(j) for j in per_arm)):
        order += [jobs[row] for jobs in per_arm if row < len(jobs)]
    return order


def command(job):
    data = DATASETS[job['dataset']]
    argv = [str(data['python']), '-m', '%s.%s.run' % (PKG, job['dataset']), '--episodes-dir', str(data['episodes']),
            '--scenes-dir', str(data['scenes']), '--scenes', job['scene'], '--output', str(job['out']),
            '--shards', str(job['shards']), '--shard-index', str(job['index'])] + COMMON + job['flags']
    if (job['out'] / 'run.json').is_file():
        argv += ['--resume', '--resume-accepting-changes', 'source_sha256']   # the snapshot gained a test file only
    return argv


def alive(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.status == 200
    except Exception:
        return False


def ensure_services(root):
    """Restart this campaign's own Ollama, and stand up a BLIP-2 host if the shared one is gone."""
    services = root / 'services'
    services.mkdir(exist_ok=True)
    if not alive(LLM_URL + '/api/tags'):
        log('Ollama at %s is down: starting it' % LLM_URL)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OLLAMA_HOST=LLM_URL[len('http://'):],
                   OLLAMA_MODELS=str(Path.home() / 'models/objnav/ollama'), OLLAMA_NO_CLOUD='1',
                   OLLAMA_NUM_PARALLEL='2', OLLAMA_MAX_LOADED_MODELS='1', OLLAMA_CONTEXT_LENGTH='8192',
                   OLLAMA_KV_CACHE_TYPE='q8_0', OLLAMA_FLASH_ATTENTION='1', OLLAMA_KEEP_ALIVE='-1')
        subprocess.Popen([str(OLLAMA), 'serve'], env=env, stdout=open(services / 'ollama_11580.log', 'a'),
                         stderr=subprocess.STDOUT, start_new_session=True)
    if not alive(BLIP_URL + '/health'):
        log('BLIP-2 host at %s is down: starting this campaign\'s own' % BLIP_URL)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', ASCENT_ROOT=str(ASCENT_ROOT), PYTHONDONTWRITEBYTECODE='1',
                   PYTHONPATH=str(root / 'source'))
        subprocess.Popen([str(P31), '-u', '-m', PKG + '.mp3d.ascent_native.serve', '--port', BLIP_URL.rsplit(':', 1)[1]],
                         env=env, stdout=open(services / 'blip_host.log', 'a'), stderr=subprocess.STDOUT,
                         start_new_session=True)
    for url, name in ((LLM_URL + '/api/tags', 'Ollama'), (BLIP_URL + '/health', 'BLIP-2 host')):
        for _ in range(60):
            if alive(url):
                break
            time.sleep(10)
        else:
            raise RuntimeError('%s did not come up at %s' % (name, url))


class Gate:
    """The repository's VRAM gate, plus a host-RAM floor.

    ``<root>/renderer_mib`` (MiB per worker) and ``<root>/vram_cap_pct`` (share of the card) retune it live.
    """

    def __init__(self, vram, root):
        self.vram, self.root, self.last_reason = vram, root, None

    def ready(self):
        self.vram.renderer_mib = read_cap(self.vram.renderer_mib, self.root / 'renderer_mib') or self.vram.renderer_mib
        self.vram.cap_fraction = min(read_cap(round(100 * self.vram.cap_fraction), self.root / 'vram_cap_pct'), 98) / 100.0
        available = int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1]) // 1024
        if available < 7000:
            self.last_reason = 'RAM: %d MiB available < 7000' % available
            return False
        ok = self.vram.ready()
        self.last_reason = self.vram.last_reason
        return ok

    def started(self):
        self.vram.started()


def run(root):
    sys.path.insert(0, str(root / 'source'))
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.shard_pool import PoolJob, VramGate, run_pool
    attempts_file = root / 'attempts.json'
    attempts = json.loads(attempts_file.read_text()) if attempts_file.is_file() else {}
    while True:
        todo = [j for j in plan(root) if not (j['out'] / 'summary.json').is_file()
                and attempts.get(str(j['out']), 0) < MAX_ATTEMPTS]
        if not todo:
            return
        ensure_services(root)
        jobs = []
        for j in todo:
            key = str(j['out'].relative_to(root))
            attempts[str(j['out'])] = attempts.get(str(j['out']), 0) + 1
            env = dict(PYTHONPATH=str(root / 'source'), HABITAT_SIM_LOG='quiet', CUDA_VISIBLE_DEVICES='0', **j['env'])
            jobs.append(PoolJob(key, command(j), j['out'].parent / ('shard_%d.console.log' % j['index']), env,
                                directory=j['out']))
        attempts_file.write_text(json.dumps(attempts, indent=1))
        log('round: %d shards to run' % len(jobs))

        def beat(running, pending):
            write_progress(root, running, pending)
            if not (alive(LLM_URL + '/api/tags') and alive(BLIP_URL + '/health')):
                log('a service is down mid-round; its shards will fail and be retried next round')

        codes, unstarted = run_pool(jobs, cap=lambda: read_cap(12, root / 'jobs'),
                                    gate=Gate(VramGate(900, 0.94, spacing_s=30.0), root), heartbeat=beat,
                                    log=log, stall_s=45 * 60.0)
        write_progress(root, 0, 0)
        if unstarted:
            log('drained with %d unstarted; stopping before publishing' % len(unstarted))
            raise SystemExit(3)
        failed = [k for k, c in codes.items() if c != 0]
        log('round done: %d ok, %d failed %s' % (len(codes) - len(failed), len(failed), failed[:10]))


def rows(root, arm):
    out = []
    for path in sorted((root / arm).glob('*/shard_*/episodes.jsonl')):
        out += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_id = {r['episode_id']: r for r in out}
    return list(by_id.values())


def write_progress(root, running, pending):
    total = {arm: sum(scene_counts(ARMS[arm][0]).values()) for arm in ARMS}
    progress = {'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'running': running, 'pending': pending}
    for arm in ARMS:
        r = rows(root, arm)
        progress[arm] = dict(done=len(r), total=total[arm],
                             sr=round(sum(bool(x['success']) for x in r) / len(r), 4) if r else None,
                             spl=round(sum(x['spl'] for x in r) / len(r), 4) if r else None)
    (root / 'progress.json').write_text(json.dumps(progress, indent=1))


def mean_ci(values, seed=17, n=2000):
    """Mean and a 95 % percentile bootstrap interval."""
    if not values:
        return float('nan'), float('nan'), float('nan')
    rng = random.Random(seed)
    m = sum(values) / len(values)
    boots = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    return m, boots[int(0.025 * n)], boots[int(0.975 * n) - 1]


def metrics(rs):
    sr = mean_ci([float(bool(r['success'])) for r in rs])
    spl = mean_ci([float(r['spl']) for r in rs])
    return dict(n=len(rs), sr=sr, spl=spl, soft_spl=sum(r['soft_spl'] for r in rs) / max(len(rs), 1),
                dtg=sum(r['distance_to_goal_m'] for r in rs) / max(len(rs), 1),
                steps=sum(r['steps'] for r in rs) / max(len(rs), 1),
                errors=sum(1 for r in rs if r.get('agent_error')))


def fmt(ci):
    return '%.3f [%.3f, %.3f]' % ci


def paired(a, b, key):
    """Mean of a - b over common episodes, with a bootstrap interval; ``key`` reads the score from a row."""
    common = sorted(set(a) & set(b))
    return len(common), mean_ci([key(a[i]) - key(b[i]) for i in common])


def dig(value, path):
    """``value[a][b]...`` for the dotted ``path``, or ``None`` when a key is missing."""
    for key in path.split('.'):
        value = value.get(key) if isinstance(value, dict) else None
    return value


PROVENANCE = (('simulator', 'runtime.habitat-sim'), ('starts validated', 'reference_habitat_sim_version_match'),
              ('target closing / STOP', 'method.target_closing.method'), ('frontier model', 'method.frontier_search.model'),
              ('frontier prompt', 'method.frontier_search.prompt'), ('LLM backend', 'method.llm.backend'),
              ('reasoning model', 'method.llm.reasoning_model'), ('detector', 'method.detector.model'))


def provenance(root, arm, rs):
    """What every shard's ``run.json`` and every episode row of ``arm`` recorded, as {label: sorted distinct values}."""
    configs = [json.loads(p.read_text())['config'] for p in sorted((root / arm).glob('*/shard_*/run.json'))]
    found = {label: sorted({str(dig(c, path)) for c in configs}) for label, path in PROVENANCE}
    latency = collections.Counter()
    for r in rs:
        for name, entry in (dig(r, 'agent_info.policy.exploration_metrics.latency') or {}).items():
            if isinstance(entry, dict) and entry.get('count'):
                latency[name + '.count'] += entry['count']
                latency[name + '.ms'] += entry['total_ms']
    found['shards'] = [str(len(configs))]
    found['model calls'] = ['frontier scoring %d (mean %.0f ms)' % (latency['frontier_vlm.count'], latency['frontier_vlm.ms']
                                                                   / max(latency['frontier_vlm.count'], 1))]
    found['other LLM roles called'] = sorted({n.rsplit('.', 1)[0] for n in latency} & {'room_llm', 'llm', 'node_oracle'}) or ['none']
    return found


def provenance_lines(root, arms):
    """The summary's verified-provenance table, one column per arm, read from the raw shards."""
    found = {arm: provenance(root, arm, rs) for arm, rs in arms.items()}
    lines = ['## Verified provenance (read from every shard `run.json` and episode row)', '',
             '| field | ' + ' | '.join(arms) + ' |', '|---|' + '---|' * len(arms)]
    for label in [label for label, _ in PROVENANCE] + ['shards', 'model calls', 'other LLM roles called']:
        lines.append('| %s | %s |' % (label, ' | '.join(', '.join(found[arm][label]) for arm in arms)))
    return lines + ['', '`legacy` target closing is our RPT* approach and STOP, not ASCENT\'s actor or PointNav: GT perception '
                    'never loads the ASCENT pipeline. The perception is the simulator\'s semantic sensor, so no detector '
                    'or segmenter model ran in any arm. In the BLIP-2 arms `config.policy.frontier_search.prompt` still '
                    'reads `boxed-frontier-v2`; that is the policy\'s default label, not what ran. `config.method` and '
                    'the per-call latency in the table show which scorer answered. The Qwen3-VL arms record '
                    'Qwen3-VL as the reasoning model too, but no room or other LLM role was ever called.', '']


def report(root):
    """Write the results directories and return their paths (relative to the repository)."""
    written = []
    for dataset in ('mp3d', 'hm3d'):
        base = {r['episode_id']: r for r in csv.DictReader(open(BASELINES[dataset]))}
        for r in base.values():
            r.update(success=r['success'] == '1', spl=float(r['spl']), soft_spl=float(r['soft_spl']),
                     distance_to_goal_m=float(r['distance_to_goal_m']), steps=int(r['steps']))
        arms = {arm: rows(root, arm) for arm in ARMS if ARMS[arm][0] == dataset}
        rel = Path('sparx_agency/tasks/planning/objnav_benchmark_runtime') / dataset / 'results' / ('%s_v1_%s' % (dataset, RESULT_NAME))
        dest = root / 'publish' / rel
        dest.mkdir(parents=True, exist_ok=True)
        total = sum(scene_counts(dataset).values())
        lines = ['# %s v1 val -- GT validation of the current method (%s)' % (dataset.upper(), RESULT_NAME), '',
                 'Both arms: `--agent rpt --perception ground-truth`, cognav_cc frontier clustering, seed 17, '
                 'simulator %s. Baseline: the November full-split GT run `%s` (qwen2.5:3b, both LLM roles).'
                 % ('habitat-sim 0.2.4',
                    BASELINES[dataset].parent.name), '',
                 '| run | episodes | SR [95% CI] | SPL [95% CI] | SoftSPL | DTG m | steps | agent errors |',
                 '|---|---|---|---|---|---|---|---|']
        b = metrics(list(base.values()))
        lines.append('| baseline (Nov GT) | %d | %s | %s | %.3f | %.2f | %.0f | %d |'
                     % (b['n'], fmt(b['sr']), fmt(b['spl']), b['soft_spl'], b['dtg'], b['steps'], b['errors']))
        for arm, rs in arms.items():
            m = metrics(rs)
            lines.append('| %s | %d of %d | %s | %s | %.3f | %.2f | %.0f | %d |'
                         % (arm, m['n'], total, fmt(m['sr']), fmt(m['spl']), m['soft_spl'], m['dtg'], m['steps'],
                            m['errors']))
        lines += ['', '## Paired differences (same episode IDs; positive = the first run is better)', '',
                  '| comparison | paired episodes | dSR [95% CI] | dSPL [95% CI] |', '|---|---|---|---|']
        index = {arm: {r['episode_id']: r for r in rs} for arm, rs in arms.items()}
        pairs = [(arm, 'baseline', index[arm], base) for arm in index]
        names = list(index)
        if len(names) == 2:
            pairs.append((names[0], names[1], index[names[0]], index[names[1]]))
        for x, y, a, c in pairs:
            n, dsr = paired(a, c, lambda r: float(bool(r['success'])))
            _, dspl = paired(a, c, lambda r: float(r['spl']))
            lines.append('| %s - %s | %d | %s | %s |' % (x, y, n, fmt(dsr), fmt(dspl)))
        lines += ['', '## Per category (SR)', '', '| category | n | baseline | ' + ' | '.join(arms) + ' |',
                  '|---|---|---|' + '---|' * len(arms)]
        for cat in sorted({r['target_category'] for r in base.values()}):
            bc = [r for r in base.values() if r['target_category'] == cat]
            cells = []
            for rs in arms.values():
                cr = [r for r in rs if r['target_category'] == cat]
                cells.append('%.3f' % (sum(bool(r['success']) for r in cr) / len(cr)) if cr else '-')
            lines.append('| %s | %d | %.3f | %s |' % (cat, len(bc), sum(r['success'] for r in bc) / len(bc), ' | '.join(cells)))
        lines += [''] + provenance_lines(root, arms)
        lines += ['The baseline also ran habitat-sim 0.2.4 with validated starts (its `run.json`). The arms kept lean '
                  'records only: per-episode rows and console logs, no step logs or recordings. They stay in `%s` on '
                  'the machine that ran it; re-run an episode with `--episode-ids ... --record-log-only` to inspect it.'
                  % root, '']
        (dest / 'summary.md').write_text('\n'.join(lines))
        fields = ['arm', 'episode_id', 'scene_id', 'target_category', 'success', 'spl', 'soft_spl',
                  'distance_to_goal_m', 'shortest_path_m', 'path_length_m', 'steps', 'termination', 'agent_error', 'wall_s']
        with open(dest / 'episodes.csv', 'w', newline='') as stream:
            writer = csv.DictWriter(stream, fields, extrasaction='ignore')
            writer.writeheader()
            for arm, rs in arms.items():
                for r in sorted(rs, key=lambda r: r['episode_id']):
                    writer.writerow(dict(r, arm=arm, success=int(bool(r['success']))))
        for arm in arms:
            first = next(iter(sorted((root / arm).glob('*/shard_*/run.json'))), None)
            if first is not None:
                shutil.copy(first, dest / ('%s_run.json' % arm))
        written.append(rel)
    return written


def publish(root):
    """Commit the code and the results on BRANCH and push; a fresh worktree if the session's is gone."""
    written = report(root)
    tree = WORKTREE
    if not (tree / '.git').exists():
        tree = root / 'publish_worktree'
        if not tree.exists():
            subprocess.run(['git', '-C', str(Path.home() / 'GIT/TheAgency'), 'fetch', 'origin'], check=False)
            subprocess.run(['git', '-C', str(Path.home() / 'GIT/TheAgency'), 'worktree', 'add', '-B',
                            BRANCH + '-results', str(tree), 'e2ec4678'], check=True)
            for rel in ('sparx_agency', 'scripts/run_gt_validation.py'):
                src, dst = root / 'source' / rel, tree / rel
                if src.is_dir():
                    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', 'results'))
                else:
                    shutil.copy(src, dst)
    for rel in written:
        shutil.copytree(root / 'publish' / rel, tree / rel, dirs_exist_ok=True)
    git = lambda *a, **k: subprocess.run(['git', '-C', str(tree)] + list(a), check=True, **k)
    git('add', '-A', 'sparx_agency', 'scripts/run_gt_validation.py')
    message = ('exp: validate RPT* under GT perception on full MP3D and HM3D val\n\n'
               '- Add a BLIP-2 ITC frontier scorer for ground-truth perception so a GT run keeps the ASCENT preset scorer.\n'
               '- Run GT+BLIP and GT-only (Qwen3-VL frontiers, no BLIP, no detectors) arms on both full v1 val splits.\n'
               '- Record per-arm metrics, per-category SR and paired differences against the November GT baselines.\n\n'
               'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n')
    if subprocess.run(['git', '-C', str(tree), 'diff', '--cached', '--quiet']).returncode != 0:
        git('commit', '-m', message)
    branch = subprocess.run(['git', '-C', str(tree), 'rev-parse', '--abbrev-ref', 'HEAD'], check=True,
                            capture_output=True, text=True).stdout.strip()
    for attempt in range(5):
        if subprocess.run(['git', '-C', str(tree), 'push', '-u', 'origin', branch]).returncode == 0:
            log('pushed %s' % branch)
            (root / 'PUBLISHED').write_text(branch + '\n')
            return
        time.sleep(300)
    raise SystemExit('push failed five times; the commit is local in %s' % tree)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=ROOT_DEFAULT)
    parser.add_argument('--finish-only', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if not args.finish_only:
        run(root)
    publish(root)


if __name__ == '__main__':
    main()
