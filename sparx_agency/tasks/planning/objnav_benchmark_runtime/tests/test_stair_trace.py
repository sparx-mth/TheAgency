"""RedNet transport failures must survive the recording boundary."""
import json
from types import SimpleNamespace

import pytest
import requests

from sparx_agency.tasks.planning.objnav_benchmark_runtime.inference_trace import seal_steps, trace_action


def test_failed_stair_request_is_not_a_navigation_loss(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise requests.Timeout('no response')

    monkeypatch.setattr(requests.Session, 'send', timeout)
    with trace_action(None) as audit:
        with pytest.raises(requests.Timeout):
            requests.post('http://127.0.0.1:18117/stairs', json={'rgb': 'private pixels'}, timeout=1)
    event, = audit['http']
    assert event['path'] == '/stairs' and event['transport_error'] == 'Timeout'
    assert 'private pixels' not in json.dumps(event)
    step = dict(step=0, frontier_geometry={}, pose={}, method={}, audit=audit, decision=dict(action='STOP'))
    (tmp_path / 'steps.jsonl').write_text(json.dumps(step) + '\n')
    row = SimpleNamespace(episode_id='test/0', steps=1, agent_error=None)
    assert '/stairs' in seal_steps(tmp_path, row)
