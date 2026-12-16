"""Offline native train-view probe; counts are not policy outcomes or a visibility oracle."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from scripts.mp3d_train_views import queries
from sparx_agency.core.common.math.bbox import iou
from sparx_agency.core.mapping.detection.ascent import AscentDetector
from sparx_agency.core.mapping.detection.ascent_grounding import AscentGroundingDetector
from sparx_agency.core.mapping.detection.ascent_releases import RELEASES
from sparx_agency.core.mapping.detection.ascent_vocabulary import CAPTION, GOALS, OPEN_SCORE
from sparx_agency.core.mapping.detection.grounding_dino import GroundingDinoConfig
from sparx_agency.core.planning.object_search.perception.target_prompts import target_stair_prompts
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import read, require, save


SHORT = {
    'shower': ('shower', 'shower stall', 'shower enclosure', 'glass shower door'),
    'seating': ('bench', 'pew', 'church pew', 'built in bench'),
    'sink': ('sink', 'washbasin', 'bathroom sink', 'kitchen sink'),
    'chest_of_drawers': ('chest of drawers', 'dresser', 'nightstand'),
    'counter': ('countertop', 'kitchen counter', 'counter'),
    'plant': ('potted plant', 'houseplant', 'plant'),
    'picture': ('picture', 'painting', 'framed picture', 'wall art'),
}


def match(predictions, refs, distractors):
    """One-to-one IoU >= .5; a second claim on one object is extra. O(boxes × refs)."""
    remaining, hits, competing = list(refs), 0, 0
    for pred in sorted(predictions, key=lambda p: -p['score']):
        best, idx = max(((iou(pred['box'], b), i) for i, b in enumerate(remaining)), default=(0., -1))
        if best >= .5:
            hits += 1
            remaining.pop(idx)
        elif any(iou(pred['box'], b) >= .5 for b in distractors):
            competing += 1
    return dict(boxes=len(predictions), matched_boxes=hits, competing=competing,
                matched_view=int(hits > 0), negative_claim=int(not refs and bool(predictions)))


def proposal(box, source):
    """Serialize only diagnostic prediction data. O(1)."""
    return dict(box=list(map(float, box.bbox_xyxy)), label=box.label, score=float(box.score), source=source)


def inspect(detector, rgb, category, *, confirm=False):
    """Evaluate the live routing and independent queries without reusing a mutated prompt. O(proposals)."""
    labels = mp3d_label_mapper().target_labels(category)
    detector.set_prompts(target_stair_prompts(labels))
    start = time.monotonic()
    kept = [d for d in detector.detect(rgb) if labels.accepts(d.label)]
    end = time.monotonic()
    evidence = detector.diagnostics()
    gate = evidence['goal_filter'][category]
    require(len(kept) == len(gate['sources']), 'Unattributed accepted detection')
    main = [proposal(d, source) for d, source in zip(kept, gate['sources'])]
    variants = {'routed': main}
    if category == 'picture':
        variants['literal'] = [p for p in main if p['source'] == 'open']
        variants['with_alias'] = [p for p in main if p['source'] != 'picture_retry']
        variants['retry_only'] = [p for p in main if p['source'] == 'picture_retry']
        h, w = rgb.shape[:2]
        variants['localized'] = [p for p in main if p['source'] != 'photograph_alias'
                                 or p['box'][0] > .05 * w or p['box'][1] > .05 * h
                                 or p['box'][2] < .95 * w or p['box'][3] < .95 * h]
    if confirm:
        # Agreement can only add a box on a direct miss. Removing it exactly
        # reconstructs the earlier route on the same native forward pass.
        variants['direct'] = [p for p in main if p['source'] != 'agreement']
        return dict(proposals=variants, main_seconds=end - start, main_decode=evidence['decode'],
                    gate=gate, picture_retry=evidence['picture_retry'])
    if category in ('plant', 'sink'):
        # Both models already run. Estimate a side-effect-free fallback from the exact full caption.
        opened = detector.open_detector.detect(rgb)
        variants['full_open_fallback'] = main or [proposal(d, 'open') for d in opened
                                                 if d.label == GOALS[category] and d.score >= OPEN_SCORE]
    start_short = time.monotonic()
    short = detector._open_query(rgb, SHORT[category])
    short_time = time.monotonic() - start_short
    require(detector.open_detector.caption == CAPTION + ' stair .', 'Main caption was not restored')
    variants['short_fallback'] = main or [proposal(d, 'short') for d in short if d.score >= OPEN_SCORE]
    return dict(proposals=variants, main_seconds=end - start, short_seconds=short_time,
                short_decode=detector.open_detector.decode_log, short_raw=[proposal(d, 'short') for d in short],
                main_decode=evidence['decode'], gate=gate, picture_retry=evidence['picture_retry'])


def summarize(rows):
    """Separate missing-positive, extra-positive, negative and competing claims. O(rows × boxes × refs)."""
    table = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        category = row['category']
        refs = row['refs'].get(category, [])
        require(bool(refs) == (row['role'] == 'visible'), 'Inconsistent annotations')
        others = [b for label, boxes in row['refs'].items() if label != category for b in boxes]
        for variant, boxes in row['proposals'].items():
            counts = table[category][variant]
            counts[row['role']] += 1
            counts.update(match(boxes, refs, others))
    return {cat: {variant: dict(c, precision=c['matched_boxes'] / c['boxes'] if c['boxes'] else None,
                                view_recall=c['matched_view'] / c['visible'] if c['visible'] else None)
                  for variant, c in variants.items()} for cat, variants in table.items()}


def main():
    """Run on a local native detector environment, never inside a scored episode. O(images × inference)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--confirm-agreement', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Hide CUDA devices; this probe is CPU only')
    os.environ['MP3D_ASCENT_AGREEMENT'] = 'both' if args.confirm_agreement else 'off'
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    idx = args.frames / 'index.json'
    panel = list(queries(read(idx)))
    if args.confirm_agreement:
        panel = [item for item in panel if item[0] in ('seating', 'sink', 'picture')]
    cfg = AscentDetector().cfg
    if not isinstance(cfg.open_vocab_config, GroundingDinoConfig):
        raise ValueError('Expected native GroundingDINO configuration')
    detector = AscentDetector(replace(cfg, closed=replace(cfg.closed, device='cpu'),
                                      open_vocab_config=replace(cfg.open_vocab_config, device='cpu')))
    opened = detector.open_detector
    if not isinstance(opened, AscentGroundingDetector) or opened.caption != CAPTION + ' stair .':
        raise ValueError('Unexpected native main query')
    save(args.output / 'receipt.json', dict(panel=hashlib.sha256(idx.read_bytes()).hexdigest(),
                                           torch=version('torch'), short=SHORT, caption=opened.caption,
                                           agreement=detector.agreement,
                                           releases={k: v.sha256 for k, v in RELEASES.items()}, selection_seed=17))
    samples = []
    with (args.output / 'views.jsonl').open('x') as stream:
        for category, role, row in panel:
            frame = (args.frames / row['file']).read_bytes()
            require(hashlib.sha256(frame).hexdigest() == row['sha256'], 'Changed view')
            bgr = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError('Undecodable frame: ' + row['file'])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            result = dict(category=category, role=role, file=row['file'], refs=row['refs'],
                          **inspect(detector, rgb, category, confirm=args.confirm_agreement))
            samples.append(result)
            stream.write(json.dumps(result, allow_nan=False) + '\n')
            stream.flush()
    save(args.output / 'summary.json', summarize(samples))


if __name__ == '__main__':
    main()

