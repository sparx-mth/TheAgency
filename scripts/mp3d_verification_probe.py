"""Prompt discrimination on fixed, annotated training crops. Not policy precision or SR."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from scripts import run_mp3d_conversion as trial
from scripts.mp3d_train_views import queries
from sparx_agency.core.common.math.bbox import xyxy_area
from sparx_agency.core.mapping.detection.ascent_vocabulary import GOALS
from sparx_agency.core.mapping.topology.llm_client import LLMClient, LLMConfig
from sparx_agency.core.planning.object_search.closing.ascent_verifier import (
    MATCH_THRESHOLD, SYSTEM, candidate_view)
from sparx_agency.core.planning.object_search.frontier_views.scoring import frontier_probability
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import read, require, save


QUESTION = ('The left panel is the candidate. The right panel shows the same region in red for context. '
            'The proposed class may be wrong. Judge only the object in the crop. '
            'Do not infer a match from the room or another nearby object. '
            'If absent, ambiguous or unrecognizable, use zero. Return only JSON: '
            '{"probability": <number from 0 to 1>}.')


def compare(frames, output, client):
    """Counterbalance query order per fixed crop, with the same class text. O(views × inference)."""
    counts = defaultdict(Counter)
    with (output / 'scores.jsonl').open('x') as stream:
        for i, (category, role, row) in enumerate(queries(read(frames / 'index.json'))):
            content = (frames / row['file']).read_bytes()
            require(hashlib.sha256(content).hexdigest() == row['sha256'], 'Changed view')
            bgr = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError('Invalid probe image')
            box = max(row['refs'][row['focus']], key=xyxy_area)
            view = candidate_view(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), box)
            name = GOALS[category].replace('|', '/')
            prompts = [('original', SYSTEM, f'Seems like there is a {name} ahead.'),
                       ('neutral', QUESTION, f'Is this candidate a {name}?')]
            scores = {}
            for variant, system, user in prompts[::1 if i % 2 else -1]:
                value = frontier_probability(client.chat_json(system, user, image_jpeg=view))
                scores[variant] = value
                counts[category][variant + '_' + role] += int(value >= MATCH_THRESHOLD)
            counts[category][role] += 1
            stream.write(json.dumps(dict(file=row['file'], target=category, focus=row['focus'], role=role,
                                         box=box, scores=scores, crop=hashlib.sha256(view).hexdigest())) + '\n')
            stream.flush()
    return dict(counts)


def main():
    """Run a private, admission-checked probe. O(views × inference)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    require(not subprocess.check_output(['nvidia-smi', '-i', '0', '--query-compute-apps=pid',
                                         '--format=csv,noheader']).strip(), 'GPU already in use')
    args.output.mkdir(parents=True, exist_ok=False)
    env = trial.environment(trial.REPO, 'train', 'native')
    cfg = LLMConfig(model=trial.MODEL, base_url=env['LLM_BASE_URL'], seed=17, temperature=0.,
                    num_ctx=8192, num_batch=256, max_tokens=32, timeout_s=120.)
    start = time.monotonic()
    with (args.output / 'vlm.log').open('xb') as log, trial.rt.private_server(
            trial.REPO, trial.MODEL, env, log, port=trial.VLM):
        identity, _ = trial.admission(trial.REPO, env, 1)
        results = compare(args.frames, args.output, LLMClient(cfg))
    save(args.output / 'summary.json', dict(served_digest=identity, model=trial.MODEL, seed=17,
                                          original=SYSTEM, neutral=QUESTION, threshold=MATCH_THRESHOLD,
                                          results=results, elapsed_s=time.monotonic() - start))


if __name__ == '__main__':
    main()
