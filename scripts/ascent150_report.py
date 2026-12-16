"""Offline CSV150 scoring: python -m scripts.ascent150_report ARM [--control ARM]."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from scripts import mp3d_conversion_report as report


CSV_SHA = '56bad69ec94200d813a03cab67bfaa4056d41410feead56d9b2ba478b4409ba3'


def score(rows: dict[str, dict], reference: dict[str, dict]):
    report.require(len(rows) == len(reference) == 150 and rows.keys() == reference.keys(), 'CSV coverage')
    pairs = {}
    transitions, failures = Counter(), Counter()
    ours = baseline = Decimal(0)
    wins = 0
    for key in sorted(rows):
        row = rows[key]
        ref = reference[key]
        report.require(row['category'] == ref['target'] and row['scene'] == ref['scene'], key)
        old, new = int(ref['ascent_success']), int(row['success'])
        a, b = Decimal(ref['ascent_spl']), Decimal(str(row['spl']))
        report.require(0 <= a <= old <= 1 and 0 <= b <= new <= 1, 'Invalid SPL: ' + key)
        wins += old
        baseline += a
        ours += b
        transitions[('both_failed', 'ours_only', 'ascent_only', 'both_won')[2 * old + new]] += 1
        if not new:
            failures[row['stop'] + ':' + row['category']] += 1
        pairs[key] = dict(target=row['category'], success=new, spl=float(b), steps=row['steps'],
                          stop=row['stop'], ascent_success=old, ascent_spl=float(a))
    metrics = report.metrics(list(rows.values()))
    return dict(csv_sha256=CSV_SHA, ascent=dict(successes=wins, sr=wins/150, spl=float(baseline/150)),
                ours=metrics, beat_both=metrics['successes'] > wins and ours > baseline,
                transitions=transitions, failures=failures, pairs=pairs)


def load(arm):
    receipt = report.read(arm / 'receipt.json')
    report.require((arm / 'elapsed.json').is_file() and receipt['split'] == 'val'
                   and receipt['sam'] == 'native' and receipt['block'] == 'cognav_cc', 'Invalid arm')
    return report.records(arm / 'run')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', type=Path)
    parser.add_argument('--control', type=Path)
    parser.add_argument('--csv', type=Path, default=Path.home() / 'Downloads/ascent150_episodes.csv')
    args = parser.parse_args()
    raw = args.csv.read_bytes()
    report.require(hashlib.sha256(raw).hexdigest() == CSV_SHA, 'Reference changed')
    reference = {r['episode_id']: r for r in csv.DictReader(raw.decode().splitlines())}
    rows = load(args.arm)
    result = score(rows, reference)
    result['revision'] = report.read(args.arm / 'receipt.json')['revision']
    if args.control:
        result['control_comparison'] = report.paired(load(args.control), rows)
    with (args.arm / 'paired.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k != 'pairs'}, indent=2))


if __name__ == '__main__':
    main()

