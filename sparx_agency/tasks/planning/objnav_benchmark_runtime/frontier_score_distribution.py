"""Export an empirical frontier VLM distribution from an existing raw arm; never run inference.

Pass the arm directory, --model and --ids (an ordered JSON list of starts). Works with
scene/episodes.jsonl or scene/shard_*/episodes.jsonl. Count successful responses once,
not the cached value displayed on every follow action. Outcome-only exports are insufficient.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from sparx_agency.core.planning.object_search.frontier_views.scoring import frontier_probability


def score_events(policy):
    """Yield (persistent ID, revision, accepted response); reject stale/cached or incomplete ledgers."""
    cache = policy.get('llm_answers') or {}
    if cache.get('repeated', 0) or cache.get('replayed', 0):
        raise ValueError('cached/replayed probabilities are not independent model responses')
    search = policy['frontier_search']
    count = 0
    for i, node in search['nodes'].items():
        if node['scored_step'] is not None and not node.get('history'):
            raise ValueError(f'ID {i} has no raw scoring history')
        previous = -1
        for revision, event in enumerate(node.get('history', ()), 1):
            frontier_probability(event)
            if event['step'] <= previous:
                raise ValueError(f'unordered score revisions for ID {i}')
            previous = event['step']
            count += 1
            yield int(i), revision, event
    failures = policy['exploration_fallback']['stats'].get('frontier_vlm_failures', 0)
    if count + failures != search['calls']:
        raise ValueError('raw scores and service failures do not account for every attempted call')


def distribution(counts):
    n = sum(counts.values())
    values = np.repeat(sorted(counts), [counts[p] for p in sorted(counts)])
    quantiles = (0, 10, 25, 50, 75, 90, 95, 100)
    return dict(responses=n, histogram=[dict(p=p, count=counts[p]) for p in sorted(counts)],
                percent_exactly_005=100*counts.get(.05, 0)/n if n else None,
                quantiles=dict(zip(map(str, quantiles), map(float, np.percentile(values, quantiles)))) if n else {})


def from_journals(arm, model, ids):
    wanted = set(ids)
    if not ids or len(ids) != len(wanted):
        raise ValueError('expected distinct, nonempty episode IDs')
    shards = sorted(arm.glob('*/shard_*/episodes.jsonl'))
    paths = shards or sorted(arm.glob('*/episodes.jsonl'))
    if not paths and (arm/'episodes.jsonl').is_file():
        paths = [arm/'episodes.jsonl']
    counts, seen, identities, profiles, attempts = Counter(), set(), set(), set(), 0
    for journal in paths:
        cfg = json.loads((journal.parent/'run.json').read_text())['config']
        if wanted.isdisjoint(cfg['selected_episode_ids']):
            continue
        m = cfg['method']
        if (m['llm_identity']['model'] != model or m['pipeline_variant'] != 'rpt' or m.get('llm_answers')
                or not cfg['starts_validated'] or cfg['excluded_unreachable_episode_ids']):
            raise ValueError(f'unmatched model, selection, or live inference settings: {journal}')
        if not (journal.parent/'summary.json').is_file():
            raise ValueError(f'unfinished journal: {journal}')
        identities.add(m['llm_identity']['digest'])
        profiles.add(json.dumps(m['frontier_search']['lifecycle'], sort_keys=True))
        with journal.open() as stream:
            for line in stream:
                row = json.loads(line)
                i = row['episode_id']
                if i not in wanted:
                    continue
                if i in seen or row['agent_error'] or row['termination'] == 'agent_error':
                    raise ValueError('duplicate or invalid episode: ' + i)
                pol = row['agent_info']['policy']
                counts.update(e['probability'] for _, _, e in score_events(pol))
                attempts += pol['frontier_search']['calls']
                seen.add(i)
    if seen != wanted or len(identities) != 1 or len(profiles) != 1:
        raise ValueError(f'{arm}: only {len(seen)}/{len(wanted)} requested raw episode histories, or mixed identities')
    return dict(model=model, digest=identities.pop(), lifecycle=json.loads(profiles.pop()), episodes=len(seen),
                attempted=attempts, failures=attempts-sum(counts.values()), **distribution(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--ids', type=Path, help='Exact JSON list of starts; defaults to the fixed hard-64 study IDs')
    args = parser.parse_args()
    if args.ids is None:
        from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired import hard_selection
        ids = hard_selection()
    else:
        ids = json.loads(args.ids.read_text())
    print(json.dumps(from_journals(args.arm, args.model, ids), indent=2))
