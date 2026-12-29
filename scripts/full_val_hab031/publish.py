"""Summarize one finished dataset campaign, commit its evidence and push to origin.

Usage: <python> publish.py {mp3d,hm3d}
Works in its own clone (publish/, on BRANCH), never the user's checkout. Commits even an incomplete
campaign, labelled as such, so Monday's state is on origin either way.
"""
from __future__ import annotations

import csv
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

CAMPAIGN = Path(__file__).resolve().parent
CLONE = CAMPAIGN / 'publish'
BRANCH = 'archive/ascent-custom-closing-nadav'
EVIDENCE = Path('docs/progress/evidence/067-full-val-hab031')
ASCENT_MP3D = dict(successes=977, spl=0.155)
EPISODE_FIELDS = ('episode_id', 'scene_id', 'target_category', 'success', 'spl', 'soft_spl', 'steps',
                  'termination', 'stop_called', 'distance_to_goal_m', 'shortest_path_m', 'path_length_m',
                  'agent_error', 'wall_s')


def git(*args, check=True):
    return subprocess.run(['git', *args], cwd=CLONE, check=check, text=True, capture_output=True,
                          env={'GIT_TERMINAL_PROMPT': '0', 'HOME': str(Path.home()), 'PATH': '/usr/bin:/bin'})


def episodes(run):
    rows = [json.loads(line) for path in sorted(run.rglob('episodes.jsonl')) for line in path.open() if line.strip()]
    unique = {row['episode_id']: row for row in rows}
    return [unique[key] for key in sorted(unique)]


def summary(dataset, root, rows):
    status = json.loads((root / 'status.json').read_text())
    report_path = root / 'run/campaign_summary.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    successes = sum(bool(row.get('success')) for row in rows)
    spl = sum(float(row.get('spl') or 0) for row in rows) / max(len(rows), 1)
    result = dict(dataset=dataset, phase=status.get('phase'), episodes=len(rows),
                  expected=json.loads((root / 'receipt.json').read_text())['expected_episodes'],
                  complete=bool(report.get('complete')), successes=successes,
                  success_rate=successes / max(len(rows), 1), spl=spl,
                  agent_errors=sum(row.get('agent_error') is not None for row in rows),
                  campaign_overall=report.get('overall'))
    if dataset == 'mp3d':
        result['ascent_target'] = ASCENT_MP3D
        result['beats_ascent'] = (result['complete'] and successes >= ASCENT_MP3D['successes']
                                  and spl >= ASCENT_MP3D['spl'])
    return result


def write_evidence(dataset, root, rows, result):
    out = CLONE / EVIDENCE / dataset
    out.mkdir(parents=True, exist_ok=True)
    for name in ['receipt.json', 'status.json', *sorted(p.name for p in root.glob('receipt_attempt*.json'))]:
        shutil.copy2(root / name, out / name)
    for name in ('campaign_summary.json', 'campaign_metrics.csv'):
        if (root / 'run' / name).exists():
            shutil.copy2(root / 'run' / name, out / name)
    with (out / 'episodes.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, EPISODE_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    (out / 'summary.json').write_text(json.dumps(result, indent=2))


def commit_message(dataset, result):
    state = 'complete' if result['complete'] else f"INCOMPLETE ({result['phase']})"
    head = (f"exp: full {dataset.upper()} val on Habitat 0.3.1 at fb0536f3, {result['successes']}/"
            f"{result['episodes']} SR {result['success_rate']:.4f} SPL {result['spl']:.4f}")
    body = f"Campaign {state}; {result['agent_errors']} agent errors."
    if dataset == 'mp3d':
        verdict = 'beats' if result['beats_ascent'] else 'does not beat'
        body += f" {verdict} ASCENT (>= 977 successes and >= 0.155 SPL)."
    return f'{head}\n\n{body}\n'


def push(message):
    for attempt in range(1, 7):
        git('fetch', 'origin', BRANCH)
        git('rebase', f'origin/{BRANCH}')
        if git('push', 'origin', f'HEAD:refs/heads/{BRANCH}', check=False).returncode == 0:
            return git('rev-parse', 'HEAD').stdout.strip()
        time.sleep(60 * attempt)
    raise SystemExit('push failed six times; the commit is in ' + str(CLONE))


def main():
    dataset = sys.argv[1]
    root = CAMPAIGN / f'{dataset}_full'
    with (CAMPAIGN / 'publish.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = episodes(root / 'run')
        result = summary(dataset, root, rows)
        write_evidence(dataset, root, rows, result)
        git('add', str(EVIDENCE / dataset))
        message = commit_message(dataset, result)
        git('commit', '-q', '-m', message)
        revision = push(message)
        (root / 'published.json').write_text(json.dumps(dict(result, commit=revision), indent=2))
        print(message, revision, flush=True)


if __name__ == '__main__':
    main()
