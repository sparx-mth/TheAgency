"""Integrity checks for the 0.3.1 offline campaign export."""
import gzip
import hashlib
import json

import pytest

from scripts import mp3d_visual_evidence as evidence


def test_trace_requires_the_actual_sealed_bytes(tmp_path):
    content = b'{"step":0}\n'
    row = dict(episode_id='scene/0', steps=1, action_counts={'STOP': 1})
    trace = dict(episode_id=row['episode_id'], actions=row['action_counts'], transport_errors=[],
                 steps_sha256=hashlib.sha256(content).hexdigest())
    for name in ('episode.json', 'map_journal.npz', 'trajectory.csv', 'metrics.json', 'evaluation.json'):
        (tmp_path / name).write_text(json.dumps(row))
    path = tmp_path / 'steps.jsonl.gz'
    path.write_bytes(gzip.compress(content))
    summary = tmp_path / 'trace_summary.json'
    summary.write_text(json.dumps(trace))
    assert evidence.verify_trace(tmp_path, row) == trace
    assert evidence.verify_trace(tmp_path, dict(row, action_counts={'STOP': 1, 'LOOK_UP': 0})) == trace
    with pytest.raises(ValueError, match='action counts'):
        evidence.verify_trace(tmp_path, dict(row, action_counts={'LOOK_UP': 1}))
    path.write_bytes(gzip.compress(b'{"step":1}\n'))
    with pytest.raises(ValueError, match='corrupt trace'):
        evidence.verify_trace(tmp_path, row)
    summary.write_text(json.dumps(dict(trace, transport_errors=[[0, '/stairs', 500]])))
    with pytest.raises(ValueError, match='transport error'):
        evidence.verify_trace(tmp_path, row)


def test_merge_rejects_duplicates_and_wrong_score(tmp_path):
    rows = [dict(episode_id=f'scene/{i:06d}', scene_id='scene', target_category='chair', steps=3,
                 termination='stop', agent_error=None, split='val', success=True, stop_called=True,
                 distance_to_goal_m=.05, spl=.5, soft_spl=.4, shortest_path_m=.5, path_length_m=1., wall_s=2.)
            for i in range(2195)]
    index = {row['episode_id']: evidence.metrics(row) for row in rows}
    summary = dict(overall=dict(success_rate=1., spl=.5, soft_spl=.4))
    path = tmp_path / 'scene' / 'episodes.jsonl'
    path.parent.mkdir()
    journal = ''.join(json.dumps(row) + '\n' for row in rows)
    path.write_text(journal)
    evidence.check_merged(tmp_path, list(index), index, summary)
    path.write_text(journal + json.dumps(rows[0]) + '\n')
    with pytest.raises(ValueError, match='merge'):
        evidence.check_merged(tmp_path, list(index), index, summary)
    path.write_text(journal)
    summary['overall']['spl'] = 0.
    with pytest.raises(ValueError, match='Wrong aggregate'):
        evidence.check_merged(tmp_path, list(index), index, summary)
