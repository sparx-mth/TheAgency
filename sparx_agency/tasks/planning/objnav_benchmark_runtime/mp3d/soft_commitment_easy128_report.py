"""Verify easy-128 separately from hard-128 and apply the prespecified cost tie-break."""
import argparse
from pathlib import Path

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_easy128 as easy
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_hard64 as trial
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_replication_report as paired_report


def decision(rows, contrasts):
    costs = {a: {metric: sum(r[a+'_'+metric] for r in rows) for metric in ('vlm_calls', 'mid_route')}
             for a in trial.ARMS}
    beaten = set()
    for r in contrasts:
        significant = [r['delta_'+k] for k in ('SR', 'SPL') if r['holm_'+k] < .05]
        if significant and min(significant) > 0:
            beaten.add(r['left'])
        elif significant and max(significant) < 0:
            beaten.add(r['right'])
    contenders = [a for a in trial.ARMS if a not in beaten]
    if not contenders:
        return dict(costs=costs, contenders=[], winners=[], reason='conflicting primary results')
    winners = [a for a in contenders if all(costs[a][m] == min(costs[b][m] for b in contenders) for m in costs[a])]
    reason = ('primary endpoints' if len(contenders) == 1 else 'fewest VLM calls and mid-route replans' if winners
              else 'cost metrics favor different policies')
    return dict(costs=costs, contenders=contenders, winners=winners, reason=reason)


def verify_controls(root, spec):
    original = trial.read(trial.ROOT/'experiment.json')
    previous_probe, probe = [trial.read(p/'admission.json') for p in (trial.ROOT, root)]
    model = probe['model']
    if (spec['sources'] != original['sources'] or spec['llm'] != original['llm'] or model['name'] != trial.TAG or
            probe['slots'] != previous_probe['slots'] or model['context_length'] != previous_probe['model']['context_length'] or
            model['digest'] != spec['served_digest'] or model['digest'] != previous_probe['model']['digest'] or
            not model['size_vram'] or model['size_vram'] != model['size']):
        raise ValueError('different source, model identity, context or offload')
    by_scene = {ids[0].split('/')[0]: (j, ids) for j, ids in enumerate(original['shards'])}
    for j, ids in enumerate(spec['shards']):
        ref_j, ref_ids = by_scene[ids[0].split('/')[0]]
        for arm in trial.ARMS:
            if paired_report.controls(root, arm, ids, j) != paired_report.controls(trial.ROOT, arm, ref_ids, ref_j):
                raise ValueError(f'non-selection configuration differs: {arm} shard {j}')


def publish(root):
    spec = easy.prepare(root)
    verify_controls(root, spec)
    trial.report(root, spec)  # regenerate validated triples from complete raw journals, never run inference
    rows = paired_report.load_triples(root, spec, 'easy', n=easy.N)
    stats = paired_report.comparisons(rows, study_key='easy128')
    result = decision(rows, stats)
    overlap = trial.read(root/'overlap.json')
    trial.save(root/'statistics.json', dict(pairs=len(rows), seed=17, permutations=paired_report.DRAWS, contrasts=stats,
               adjustment='Holm across three two-sided pairwise SR and SPL contrasts', decision=result))
    lines = ['# MP3D easy-128: controlled frontier commitment', '',
             'Baseline `5f4ffa3d`, rigid `f8535f2b`, softened `87e3cf06`. Ideal GT boxes and masks, seed 17, '
             '500 actions, `qwen3-vl:8b-instruct` on the RTX 4090. All rows as run; agent errors count as failures.', '',
             spec['selection_rule'], '',
             f"Geodesic min/median/max: {overlap['geodesic_min_m']:.3f} / {overlap['geodesic_median_m']:.3f} / "
             f"{overlap['geodesic_max_m']:.3f} m. Zero prior IDs or spawns reused; nearest same-house easy–hard spawn "
             f"separation {overlap['nearest_prior_spawn_m']:.4f} m. This is a short-distance cohort, not a random val sample.",
             '', *paired_report.table(rows), '', 'Counts are totals; steps and SPL are per-episode means.', '',
             '## Paired tests', '', *paired_report.test_table(stats), '',
             'Exact McNemar for SR; 100,000 paired sign-flips of episode SPL differences. Two-sided tests, Holm '
             'family-wise α=0.05 across all six. Intervals are pointwise 95% paired bootstraps within house '
             '(10,000 resamples). Nonsignificance is not equivalence.', '', '## Decision', '',
             f"Contenders: {', '.join(result['contenders']) or 'none'}. Winner(s): "
             f"{', '.join(result['winners']) or 'no joint winner'}. Rule: {result['reason']}.", '',
             '[Per-start outcomes](episodes.csv) · [Frozen selection](selection.csv) · [Overlap audit](overlap.json) · '
             '[Full-precision inference](statistics.json)']
    write_atomically(root/'comparison.md', '\n'.join(lines))
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=easy.ROOT)
    publish(parser.parse_args().root.expanduser().resolve())
