"""Small, detector-only positive/distractor control. No Habitat, trajectory replay, VLM or threshold fitting."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

from sparx_agency.core.common.math.bbox import iou
from sparx_agency.core.mapping.detection.ascent_releases import RELEASES
from sparx_agency.core.mapping.detection.ascent_vocabulary import OPEN_SCORE
from sparx_agency.core.planning.object_search.perception.target_prompts import target_stair_prompts
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.tasks.mapping.scene_graph.serve.contract import ASCENT_JPEG
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import digest, read, require, save

TARGETS = ('picture', 'shower', 'seating')


def collect(index, url):
    import cv2
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.policy_factory import detector_vocabulary
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_detector import HttpDetector

    mapper = mp3d_label_mapper()
    frames = [r for r in read(index) if r['target'] in TARGETS]
    require({r['target'] for r in frames} == set(TARGETS), 'need annotated picture, shower and seating regions')
    client = HttpDetector(url, detector_vocabulary('rpt', mapper), expected_backend='ascent', episode_scoped=True)
    records = {}
    try:
        identity = client.health()
        for r in frames:
            path = index.parent / r['image']
            require(path.name not in records and r['ref'], 'duplicate image or missing annotation')
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            row = records[path.name] = dict(truth=r['target'], refs=r['ref'],
                                           sha256=hashlib.sha256(path.read_bytes()).hexdigest(), queries={})
            for name in TARGETS:
                target = mapper.target_labels(name)
                client.set_episode_prompts(target_stair_prompts(target))
                boxes = [d for d in client.detect(rgb) if target.accepts(d.cls)]
                row['queries'][name] = dict(boxes=[d.xyxy for d in boxes], scores=[d.conf for d in boxes],
                                            wire=client.last_diagnostics['request_sha256'])
    finally:
        client.session.close()
    return dict(index_sha256=digest(frames), detector=identity, frames=records)


def compare(before, after):
    require(before['index_sha256'] == after['index_sha256'] and before['frames'].keys() == after['frames'].keys(),
            'different fixed views')
    for key in ('components', 'detector_config', 'wire'):
        require(before['detector']['metadata'][key] == after['detector']['metadata'][key], 'different native '+key)
    old, new = (run['detector']['metadata'] for run in (before, after))
    require(new['wire'] == ASCENT_JPEG and not any(meta['preprocessing'].get('picture_retry') for meta in (old, new))
            and all(new['components'][k]['checkpoint_sha256'] == r.sha256 for k, r in RELEASES.items()),
            'expected direct-array ASCENT detector probes without picture retry')
    totals = [Counter() for _ in range(2)]
    regressions = []
    positive = set()
    for name, a in before['frames'].items():
        b = after['frames'][name]
        require(all(a[k] == b[k] for k in ('sha256','truth','refs')), 'changed pixels/annotation: '+name)
        positive.add(a['truth'])
        for q in TARGETS:
            require(a['queries'][q]['wire'] == b['queries'][q]['wire'], 'different submitted RGB: '+name)
            counts = []
            for frame, total in zip((a, b), totals):
                pred = frame['queries'][q]
                require(len(pred['boxes']) == len(pred['scores']) and all(s >= OPEN_SCORE for s in pred['scores']),
                        'invalid box/threshold')
                matched = [any(iou(box, ref) >= .5 for ref in frame['refs']) for box in pred['boxes']]
                if q == frame['truth']:
                    total[q+'_matched_views'] += int(any(matched))
                else:
                    total[q+'_distractor_claims'] += sum(matched)
                counts.append(sum(matched))
            if q != a['truth'] and counts[1] > counts[0]:
                regressions.append(dict(image=name, requested=q, annotated=a['truth'], added=counts[1]-counts[0]))
    require(positive == set(TARGETS), 'incomplete distractor coverage')
    return dict(views=len(before['frames']), before=dict(totals[0]), after=dict(totals[1]),
                new_distractor_claims=regressions, passes_negative_gate=not regressions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    capture = modes.add_parser('collect')
    capture.add_argument('--resources-free', action='store_true', required=True)
    capture.add_argument('--index', type=Path, required=True)
    capture.add_argument('--url', required=True)
    audit = modes.add_parser('compare')
    audit.add_argument('before', type=Path); audit.add_argument('after', type=Path)
    for sub in (capture, audit):
        sub.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'use a fresh output')
    result = collect(args.index, args.url) if args.mode == 'collect' else compare(read(args.before), read(args.after))
    save(args.output, result)
    if result.get('passes_negative_gate') is False:
        raise SystemExit('new claims on annotated distractors; inspect report before promotion')


if __name__ == '__main__':
    main()
