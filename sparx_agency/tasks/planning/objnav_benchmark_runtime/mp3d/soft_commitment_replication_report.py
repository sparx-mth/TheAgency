"""Offline paired inference; the first hard-64 archive is read-only and never rerun."""
import argparse
import csv
import io
import itertools
from pathlib import Path
from typing import Any

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark.stats import mcnemar_exact_p, paired_permutation_p
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_hard64 as trial
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_replication as replication
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired_report import paired
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_set import sha


DRAWS = 100_000
INTS = ('SR', 'steps', 'vlm_calls', 'mid_route', 'vlm_failures')


def load_triples(root, spec, cohort, *, n=64):
    with (root/'episodes.csv').open() as f:
        rows: list[dict[str, Any]] = list(csv.DictReader(f))
    ids = spec['ids']
    if len(set(ids)) != n or len(ids) != n or [r['episode_id'] for r in rows] != ids:
        raise ValueError(f'{cohort}: incomplete, duplicate, or foreign episodes')
    for r in rows:
        if r['target'] != spec['targets'][r['episode_id']]:
            raise ValueError('target mismatch: ' + r['episode_id'])
        r['cohort'] = cohort
        for arm in trial.ARMS:
            for k in INTS:
                col = arm+'_'+k
                r[col] = int(r[col])
                if r[col] < 0:
                    raise ValueError('negative count: ' + col)
            r[arm+'_SPL'] = spl = float(r[arm+'_SPL'])
            sr, term = r[arm+'_SR'], r[arm+'_termination']
            if (sr not in (0, 1) or not 0 <= spl <= 1 or (not sr and spl != 0) or (sr and term != 'stop') or
                    term not in ('agent_error', 'stop', 'step_limit') or (term == 'agent_error') != bool(r[arm+'_error'])):
                raise ValueError('inconsistent termination: ' + arm + '/' + r['episode_id'])
    return rows


def join(first, second):
    ids = [r['episode_id'] for r in first + second]
    if len(first) != 64 or len(second) != 64 or len(set(ids)) != 128:
        raise ValueError('need two complete non-overlapping cohorts')
    return first + second


def controls(root, arm, ids, j):
    cfg = trial.read(trial.directory(root, arm, ids, j)/'run.json')['config']
    agreement = cfg.pop('published_geodesic_agreement')
    distances = cfg.pop('start_distance_summary')
    if (cfg.pop('episode_ids') != ids or cfg.pop('selected_episode_ids') != ids or not agreement['accepted'] or
            agreement['within_1mm'] != len(ids) or distances['unreachable'] or distances['episodes'] != len(ids)):
        raise ValueError('unverified starts in ' + str(root))
    return cfg  # compare the rest, including the scene navmesh, full method, renderer and source


def verify_studies(original, new):
    a, b = [trial.read(p/'experiment.json') for p in (original, new)]
    if (a != trial.read(replication.ORIGINAL/'experiment.json') or
            sha(original/'episodes.csv') != b['original_csv_sha256'] or
            sha(replication.ORIGINAL/'episodes.csv') != b['original_csv_sha256'] or
            any(a[k] != b[k] for k in ('sources', 'llm', 'seed', 'manifest')) or
            b['revisions'] != replication.REVISIONS or sha(new/'selection.csv') != b['selection_sha256']):
        raise ValueError('original archive, selection or policy identity changed')
    admissions = [trial.read(p/'admission.json') for p in (original, new)]
    for admission in admissions:
        model = admission['model']
        if (model['digest'] != b['served_digest'] or model['name'] != trial.TAG or model['size_vram'] != model['size'] or
                not model['size_vram'] or admission['slots'] != admissions[0]['slots'] or
                model['context_length'] != admissions[0]['model']['context_length']):
            raise ValueError('inference mismatch')
    if len(a['shards']) != len(b['shards']):
        raise ValueError('different sharding')
    for j, (old_ids, new_ids) in enumerate(zip(a['shards'], b['shards'])):
        for arm in trial.ARMS:
            if controls(original, arm, old_ids, j) != controls(new, arm, new_ids, j):
                raise ValueError(f'non-selection configuration changed: {arm}, shard {j}')
    return a, b


def arm_rows(rows, arm):
    return [{**{k: r[arm+'_'+k] for k in (*INTS, 'SPL', 'termination')}, 'target': r['target']} for r in rows]


def holm(values):
    """Step-down adjusted p-values in the original comparison order."""
    result = [0.] * len(values)
    largest = 0.
    for rank, ix in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        largest = max(largest, min(1., (len(values)-rank)*values[ix]))
        result[ix] = largest
    return result


def comparisons(rows, *, study_key='hard128'):
    results, raw = [], []
    # Keep both the eight houses and the two difficulty tiers fixed when bootstrapping.
    keys = [r['cohort'] + ':' + r['episode_id'] for r in rows]
    for left, right in itertools.combinations(trial.ARMS, 2):
        a, b = arm_rows(rows, left), arm_rows(rows, right)
        effects = paired(dict(zip(keys, a)), dict(zip(keys, b)))
        sr = mcnemar_exact_p([bool(r['SR']) for r in a], [bool(r['SR']) for r in b])
        spl = paired_permutation_p([r['SPL'] for r in a], [r['SPL'] for r in b], permutations=DRAWS,
                                   seed_key=f'{study_key}/17/{left}/{right}')
        raw.extend((sr, spl))
        results.append(dict(left=left, right=right, pairs=len(rows), **effects, p_SR=sr, p_SPL=spl))
    adjusted = holm(raw)
    for j, result in enumerate(results):
        result['holm_SR'], result['holm_SPL'] = adjusted[j*2:j*2+2]
    return results


def table(rows):
    lines = ['| Policy | SR | Mean SPL | Mean actions | VLM calls | Mid-route replans | Timeouts | Failed STOPs | Errors | VLM failures |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in trial.ARMS:
        lines.append('| ' + ' | '.join(map(str, [arm, *trial.totals(arm_rows(rows, arm))])) + ' |')
    return lines


def test_table(stats):
    lines = ['| Contrast | Gained/lost | ΔSR pp [95% CI] | McNemar p | Holm p | ΔSPL [95% CI] | Sign-flip p | Holm p |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in stats:
        def effect(metric, scale):
            es, (lo, hi) = r['delta_'+metric], r['CI95_'+metric]
            return f'{scale*es:+.4f} [{scale*lo:+.4f}, {scale*hi:+.4f}]'
        lines.append(f"| {r['right']} − {r['left']} | {r['wins']}/{r['losses']} | {effect('SR', 100)} | "
                     f"{r['p_SR']:.5f} | {r['holm_SR']:.5f} | {effect('SPL', 1)} | {r['p_SPL']:.5f} | {r['holm_SPL']:.5f} |")
    return lines


def publish(original, new):
    a, b = verify_studies(original, new)
    first = load_triples(original, a, 'original')
    second = load_triples(new, b, 'replication')
    data = join(first, second)
    stats = comparisons(data)
    # Also retain the arm fields with full-precision SPL for independent recomputation.
    dest = new/'combined'
    dest.mkdir(exist_ok=True)
    text = io.StringIO()
    writer = csv.DictWriter(text, list(data[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
    write_atomically(dest/'episodes.csv', text.getvalue())
    trial.save(dest/'statistics.json', dict(pairs=128, primary_tests=6, seed=17, permutations=DRAWS,
               adjustment='Holm across three contrasts times two primary endpoints', contrasts=stats))
    lines = ['# MP3D hard-128: independent replication and pooled as-run results', '',
             'Three policies per start: baseline `5f4ffa3d`, rigid `f8535f2b`, softened `87e3cf06`.',
             'Identical source fingerprints across cohorts, Ideal GT boxes/masks, seed 17, Qwen3-VL 8B on RTX 4090.',
             'Eight distinct starts per house per cohort; zero overlap. All errors are failures; counts are totals.', '',
             '## Additional 64 only', '', *table(second), '', '## Combined 128', '', *table(data), '',
             '## Primary paired tests (right minus left)', '', *test_table(stats)]
    lines += ['', 'Two-sided exact McNemar for SR; 100,000 paired random sign flips of episode SPL differences. '
              'Holm family-wise α=0.05 across all six primary tests. Intervals are pointwise paired percentile '
              'bootstraps (10,000 resamples within cohort and scene). A failure has zero SPL, including an agent exception.',
              '', 'These are historically failure/low-SPL-enriched starts from eight houses, not a population-weighted '
              'MP3D validation score. The new cohort is independent of the first by episode, not by scene. The pooled '
              'analysis includes the previously inspected first cohort. A nonsignificant difference is not equivalence.',
              '', '[Per-episode triples](episodes.csv) · [Unrounded tests and intervals](statistics.json)']
    write_atomically(dest/'comparison.md', '\n'.join(lines))
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=trial.ROOT)
    parser.add_argument('--new', type=Path, default=replication.ROOT)
    args = parser.parse_args()
    publish(args.original, args.new)

