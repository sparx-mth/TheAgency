"""Opt-in local service timings for a dedicated single-agent recording worker."""
import base64
import gzip
import hashlib
import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from typing import Any, Dict, List
from urllib.parse import urlsplit


ASCENT_ROUTES = ('/dfine', '/gdino', '/mobile_sam', '/ram', '/blip2itm')


def native_exchange(path, body, reply):
    """Hash the actual encoded array on the wire, never a second encoding of a saved view."""
    import cv2
    import numpy as np

    payload = json.loads(body)
    image = base64.b64decode(payload.pop('image'))
    decoded = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_ANYCOLOR)
    if path == '/mobile_sam':
        reply = {'mask_sha256': hashlib.sha256(base64.b64decode(reply['cropped_mask'])).hexdigest()}
    return dict(jpeg_sha256=hashlib.sha256(image).hexdigest(), decoded_sha256=hashlib.sha256(decoded).hexdigest(),
                inputs=payload, outputs=reply)


@contextmanager
def trace_action(policy):
    """Capture model text and local predictions, never HTTP headers or RGB inputs."""
    import requests
    original = requests.Session.send
    events: List[Dict[str, Any]] = []
    gaps = getattr(policy, 'frontier_gaps', None)
    if gaps is not None:
        gaps.audit = []

    def timed(session, request, **kwargs):
        url = urlsplit(request.url)
        if (url.hostname not in ('localhost', '127.0.0.1') or request.method != 'POST'
                or not (url.path.startswith(('/api/chat', '/detect', '/segment')) or url.path in ASCENT_ROUTES
                        or url.path == '/frontier_itc')):
            return original(session, request, **kwargs)
        event: Dict[str, Any] = {'path': url.path, 'port': url.port}
        events.append(event)
        start = time.monotonic()
        try:
            response = original(session, request, **kwargs)
        except requests.RequestException as exc:
            event['transport_error'] = type(exc).__name__
            raise
        finally:
            event['seconds'] = time.monotonic() - start
        event['status'] = response.status_code
        try:
            if url.path in ASCENT_ROUTES or url.path == '/frontier_itc':
                event.update(native_exchange(url.path, request.body, response.json()))
                if 'X-Ascent-Inputs' in response.headers:
                    event['server_inputs'] = json.loads(response.headers['X-Ascent-Inputs'])
            elif url.path == '/api/chat':
                payload = json.loads(request.body)
                event['messages'] = [{k: m.get(k) for k in ('role', 'content')} for m in payload['messages']]
                event['model'] = payload['model']
                event['options'] = payload.get('options')
                reply = response.json()
                event['reply'] = reply.get('message', {}).get('content')
                event['eval_count'] = reply.get('eval_count')
                event['duration_ns'] = reply.get('total_duration')
            elif 'detect' in url.path or 'segment' in url.path:
                reply = response.json()
                if isinstance(reply, dict):
                    event['outputs'] = {k: reply[k] for k in ('boxes', 'scores', 'labels', 'detections', 'ms', 'masks') if k in reply}
                    event['mask_count'] = len(reply.get('masks') or [])
        except (ValueError, TypeError, AttributeError, KeyError):
            event['non_json_or_unknown_schema'] = True
        return response

    start = time.monotonic()
    record: Dict[str, Any] = {'http': events}
    requests.Session.send = timed
    try:
        yield record
    finally:
        requests.Session.send = original
        record['action_seconds'] = time.monotonic() - start
        record['probes'] = getattr(gaps, 'audit', None) or []
        if gaps is not None:
            gaps.audit = None


def seal_steps(folder, row):
    """Check per-step evidence and return only infrastructure failures for retry."""
    source = folder / 'steps.jsonl'
    packed = folder / 'steps.jsonl.gz'
    tmp = packed.with_suffix('.tmp')
    checksum = hashlib.sha256()
    actions, reasons, calls, seconds = Counter(), Counter(), Counter(), Counter()
    failed, recovered = [], []
    first_pruned = None
    with source.open('rb') as src, gzip.open(tmp, 'wb', compresslevel=2) as dst:
        for index, line in enumerate(src):
            step = json.loads(line)
            if step['step'] != index or not {'frontier_geometry', 'pose', 'method', 'audit'} <= step.keys():
                raise ValueError('Missing or unordered diagnostic step %s: %s' % (index, folder))
            actions[step['decision']['action']] += 1
            for probe in step['audit']['probes']:
                reasons[probe['reason']] += 1
                if probe['prune'] and first_pruned is None:
                    first_pruned = index
            exchanges = step['audit']['http']
            for position, event in enumerate(exchanges):
                path = event['path']
                calls[path] += 1
                seconds[path] += event['seconds']
                if event.get('transport_error') or event.get('status', 0) >= 500:
                    retried = any(e['path'] == path and e.get('status') == 200 for e in exchanges[position+1:])
                    (recovered if retried else failed).append([index, path, event.get('transport_error') or event['status']])
            checksum.update(line)
            dst.write(line)
    if sum(actions.values()) != row.steps and not row.agent_error:
        raise ValueError('Incomplete action journal: %s' % folder)
    verified = hashlib.sha256()
    with gzip.open(tmp, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            verified.update(block)
    if verified.digest() != checksum.digest():
        raise IOError('Trace compression verification failed')
    with tmp.open('rb') as f:
        os.fsync(f.fileno())
    tmp.replace(packed)
    summary = dict(episode_id=row.episode_id, actions=actions, pruning_reasons=reasons,
                   first_pruned=first_pruned, calls=calls, seconds=seconds, transport_errors=failed,
                   recovered_retries=recovered, steps_sha256=checksum.hexdigest())
    (folder/'trace_summary.json').write_text(json.dumps(summary, allow_nan=False)+'\n')
    source.unlink()  # The verified lossless copy is durable; never remove the only copy.
    return 'service transport failures: %s' % failed[:3] if failed else None
