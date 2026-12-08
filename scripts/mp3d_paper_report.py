"""Verify one finished arm, or publish the three-way comparison after both have passed."""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.full_val_records import IntegrityError, require
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save

from mp3d_paper_audit import DETECTOR, GT_DIR, POLICY, SAM, historical, metrics, verify, write_pairs
from mp3d_paper_val import ARMS, DIGEST, HISTORY, MODEL, SOURCE

REPO = Path(__file__).resolve().parents[1]
BRANCH = 'exp/mp3d-paper-val2195'
DEST = Path('docs/progress/entries/058')
ENTRY = DEST.with_name('058-mp3d-paper-val2195.md')


def paired(a, b):
    require(a.keys() == b.keys(), 'pair coverage differs')
    cells = {(x, y): 0 for x in (0, 1) for y in (0, 1)}
    for eid, row in a.items():
        cells[row['success'], b[eid]['success']] += 1
    wins, losses = cells[1, 0], cells[0, 1]
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / (1 << n))
    return dict(both=cells[1, 1], first_only=wins, second_only=losses, neither=cells[0, 0],
                delta_sr_pp=100 * (wins - losses) / len(a),
                delta_spl=mean(row['spl'] - b[eid]['spl'] for eid, row in a.items()), exact_mcnemar_p=p)


def report(arms, spec, exp):
    scores = {a: metrics(rows) for a, rows in arms.items()}
    # Name the subtraction direction explicitly, including the comparison to privileged perception.
    diffs = {f'{a} - {b}': paired(arms[a], arms[b]) for a, b in
             [('ascent', 'gt'), ('pigeon', 'gt'), ('ascent', 'pigeon')]}
    by_scene = {s: {a: metrics({e: r for e, r in t.items() if e.split('/')[0] == s}) for a, t in arms.items()}
                for s in spec['manifest']['scene_counts']}
    return dict(experiment=exp, detector_digests=DETECTOR, segmenter_digest=SAM, resolved_policy_hashes=POLICY,
                gt_archive=f'{HISTORY}:{GT_DIR}', scores=scores, paired=diffs, by_scene=by_scene)


def markdown(data, name):
    lines = ['# Full MP3D v1 ObjectNav validation', '',
             'All three arms cover the same **2,195 official starts in 11 scenes**. Each episode has equal weight; '
             'timeouts, unsuccessful STOPs and agent errors remain in the denominator.', '',
             '| Arm | Solved / 2,195 | SR | SPL | SoftSPL | Mean DTG (m) | Mean steps | Agent errors |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a, s in data['scores'].items():
        lines.append(f"| {'Historical Ideal GT' if a == 'gt' else a.upper()} | {s['successes']:,} | {s['sr']:.2%} "
                     f"| {s['spl']:.4f} | {s['soft_spl']:.4f} | {s['dtg']:.3f} | {s['steps']:.1f} | {s['errors']} |")
    d = data['paired']['ascent - pigeon']
    gain = d['first_only'] - d['second_only']
    outcome = ('solved the same number of starts as' if not gain else
               f"solved {abs(gain)} {'more' if gain > 0 else 'fewer'} starts than")
    lines += ['', f"ASCENT {outcome} PIGEON ({d['delta_sr_pp']:+.2f} percentage points SR). "
              f"Mean SPL changed by {d['delta_spl']:+.4f} (ASCENT minus PIGEON)."]
    lines += ['', '## Paired differences', '',
              '| First − second | Δ SR (percentage points) | Δ SPL | Both solved | First only | Second only | Neither |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for pair, d in data['paired'].items():
        lines.append(f"| {pair.upper()} | {d['delta_sr_pp']:+.2f} | {d['delta_spl']:+.4f} | {d['both']} | "
                     f"{d['first_only']} | {d['second_only']} | {d['neither']} |")
    lines += ['', '## What was compared', '',
              f'- Seed 17; Habitat-Sim MP3D v1 val; 500-action budget. Success requires STOP strictly below 0.1 m geodesic '
              f'of a published goal viewpoint. SPL and SoftSPL are fractions, not percentages. DTG averages finite '
              f'final distances; `n_dtg` in the metrics file gives its denominator.',
              f'- Both fresh arms: source `{SOURCE}`, full `rpt` exploration (anchor/rigid, RPT*, Hybrid A*), '
              f'`{MODEL}` (digest `{DIGEST[:16]}…`), 8,192-token context and MobileSAM. '
              '`ascent` uses D-FINE-X + GroundingDINO and ASCENT closing; `pigeon` uses YOLOv7-E6E + OWLv2 and '
              'PIGEON closing. These are the evaluated integrations, not complete upstream agents or legacy-closing ablations.',
              f'- Historical GT: `feat/objnav-vlm-frontiers-nadav`, artifact commit `{HISTORY}`, '
              f'`{GT_DIR}/episodes.csv` and `results.json`, filtered by dataset and exact model. '
              'Same episode identities and served VLM digest, but annotated semantic labels/masks, the historical '
              'closing/policy revision and a 4,096-token context. Gaps to GT are descriptive, not isolated detector effects.',
              '- The presets were previously screened on validation data. No pilot scores, replays or post-hoc '
              'episode exclusions were used; this is not a claim of untouched test-set performance.', '',
              '[Paired per-episode scores and recording paths](episodes.csv) · '
              '[Full-precision scores, terminations, scene breakdown and exact paired tests](metrics.json). '
              f'Fresh recording paths are relative to `runs/{name}/`; GT paths to `runs/zson_weekend_20261203/`. '
              'Raw score journals, trajectories, per-step logs, evaluator diagnostics, service logs and resource '
              'samples remain on the workstation; no videos or model weights are committed.']
    return '\n'.join(lines)


def git(*args):
    return subprocess.check_output(['git', '-C', str(REPO), *map(str, args)], text=True).strip()


def commit(paths, title, summaries):
    """Idempotent local commits; do not capture another worktree, path, or staged change."""
    require(git('branch', '--show-current') == BRANCH, 'wrong publication branch')
    git('add', '--', *paths)
    if git('diff', '--cached', '--name-only', '--', *paths):
        git('diff', '--cached', '--check', '--', *paths)
        body = '\n'.join(f'- {p}: {s}' for p, s in zip(paths, summaries)) + '\n\nProgress: 058-mp3d-paper-val2195'
        git('commit', '--only', '-m', title, '-m', body, '--', *paths)


def close_docs():
    entry, roadmap, changelog = (REPO / ENTRY, REPO / 'docs/progress/ROADMAP.md', REPO / 'CHANGELOG.md')
    original = entry.read_text().replace('- [ ]', '- [x]').rstrip()
    link = '[Verified three-way comparison](058/comparison.md)'
    write_atomically(entry, original if link in original else original + '\n\n' + link + '.')
    line = next(s for s in roadmap.read_text().splitlines() if '[entry 058]' in s)
    write_atomically(roadmap, roadmap.read_text().replace(line + '\n', '').replace(
        '## Done\n', '## Done\n' + line.replace('[ ]', '[x]') + '\n', 1).rstrip('\n'))
    addition = ('### Added (full MP3D validation)\n- [Verified ASCENT, PIGEON and matched historical Ideal GT]'
                '(docs/progress/entries/058/comparison.md) on all 2,195 starts, with episode-level scores and failure counts.')
    text = changelog.read_text()
    if addition not in text:
        write_atomically(changelog, text.replace('## [Unreleased]\n', '## [Unreleased]\n' + addition + '\n\n', 1).rstrip('\n'))
    commit([ENTRY, roadmap.relative_to(REPO), changelog.relative_to(REPO)], 'docs(planning): close full MP3D comparison',
           ['Link verified comparison', 'Mark evaluation complete', 'Index full validation results'])


def publish(root):
    require(git('branch', '--show-current') == BRANCH, 'not on the results branch')
    spec, exp = read(root / 'mp3d-v1-val.json'), read(root / 'experiment.json')
    arms = {'gt': historical(root, spec['targets'])}
    arms.update({a: verify(root, a) for a in ARMS})
    data = report(arms, spec, exp)
    data['split_spec_sha256'] = hashlib.sha256((root / 'mp3d-v1-val.json').read_bytes()).hexdigest()
    dest = REPO / DEST
    dest.mkdir(parents=True, exist_ok=True)
    write_pairs(dest / 'episodes.csv', arms, spec['targets'])
    save(dest / 'metrics.json', data)
    write_atomically(dest / 'comparison.md', markdown(data, root.name))
    paths = [DEST / n for n in ('episodes.csv', 'metrics.json', 'comparison.md')]
    commit(paths, 'exp(planning): publish full MP3D detector comparison',
           ['Preserve matched episode scores', 'Record audited aggregate metrics', 'Compare integrated blocks and GT'])
    close_docs()
    # Also expose the deliverables next to the raw artifacts in the primary workspace.
    for path in paths:
        write_atomically(root / path.name, (REPO / path).read_text().rstrip('\n'))
    save(root / 'complete.json', dict(episodes_per_arm=2195, fresh_episodes=4390, gt_commit=HISTORY,
                                     branch=BRANCH, commit=git('rev-parse', 'HEAD'), comparison=str(DEST / 'comparison.md')))


if __name__ == '__main__':
    action, base, *rest = sys.argv[1:]
    try:
        if action == 'verify' and len(rest) == 1:
            print(json.dumps(metrics(verify(Path(base), rest[0])), sort_keys=True))
        elif action == 'publish' and not rest:
            publish(Path(base))
        else:
            raise SystemExit('expected verify ROOT ARM or publish ROOT')
    except IntegrityError as exc:
        print(f'Integrity refusal: {exc}', file=sys.stderr)
        raise SystemExit(78)
