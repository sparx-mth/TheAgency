"""Entry 065. Child processes for the pinned ASCENT checkout, not an alternative policy."""
import functools
import gzip
import json
import runpy
import sys
import time
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse


def serve(model, port):
    import flask
    import torch
    from model_api.server_wrapper_out import ServerMixin

    if model == 'qwen25' and not torch.cuda.is_available():
        raise RuntimeError('No GPU for reference Qwen')
    if model == 'ram':
        # Unlike BLIP, the upstream RAM constructor defaults to CUDA even on a CPU host.
        ServerMixin.__init__ = functools.partialmethod(ServerMixin.__init__, device=torch.device('cpu'))
    start = flask.Flask.run

    def local(app, **options):
        if model == 'qwen25':
            @app.after_request
            def release_cache(response):
                # Do not retain peak generation workspace between navigation decisions.
                torch.cuda.empty_cache()
                return response
        options.update(host='127.0.0.1', threaded=False, use_reloader=False)
        return start(app, **options)

    sys.argv = [model, '--port', port]
    with patch.object(flask.Flask, 'run', local):
        runpy.run_module('model_api.' + model + '_out', run_name='__main__')


def record():
    import cv2
    import habitat_baselines.run as runner
    import numpy as np
    import requests
    from habitat import VectorEnv

    execute = runner.execute_exp
    post = requests.post
    step = VectorEnv.step
    expected = json.loads(Path('identity.json').read_text())
    frames = Path('frames')
    frames.mkdir()
    index = 0

    def timed_post(url, **kwargs):
        endpoint = urlparse(url)
        if endpoint.hostname not in ('localhost', '127.0.0.1'):
            return post(url, **kwargs)
        t = time.monotonic()
        entry = dict(step=index, path=endpoint.path, port=endpoint.port, status=0)
        try:
            # The reference vision transport otherwise reissues an in-flight CPU call after 1s.
            kwargs['timeout'] = (4, 90)
            response = post(url, **kwargs)
            entry['status'] = response.status_code
            if endpoint.path == '/blip2itm' and response.ok:
                entry['score'] = response.json().get('response')
            return response
        finally:
            entry['seconds'] = round(time.monotonic() - t, 4)
            with open('http.jsonl', 'a') as f:
                print(json.dumps(entry), file=f)

    def dispatch(env, actions):
        nonlocal index
        result = step(env, actions)
        (_, _, done, info), = result
        with open('outcomes.jsonl', 'a') as f:
            print(json.dumps(dict(step=index, action=int(np.asarray(actions).item()), done=bool(done),
                                  distance=float(info['distance_to_goal']), success=float(info['success']))), file=f)
        index += 1
        return result

    def observed_eval(*args, **kwargs):
        from ascent.ascent_policy import Ascent_Policy
        act = Ascent_Policy.act

        def observe(policy, observations, *rest, **options):
            if index == 0:
                ep, = options['current_episodes_info']
                # Habitat reindexes the one-row split; BaseEpisode only carries scene and local ID.
                content, = Path('data/datasets/objectnav/mp3d/v1/val/content').glob('*.json.gz')
                with gzip.open(content) as stream:
                    split = json.load(stream)
                start, = split['episodes']
                category = start['object_category']
                if (Path(ep.scene_id).stem != expected['scene'] or category != expected['target']
                        or int(observations['objectgoal'][0].item()) != split['category_to_task_category_id'][category]
                        or start['start_position'] != expected['position'] or start['start_rotation'] != expected['rotation']):
                    raise ValueError('Loaded Habitat start differs from the selected CSV row')
                print('START VERIFIED', expected['episode_id'], category, expected['position'], expected['rotation'])
            rgb = observations['rgb'][0].detach().cpu().numpy().copy()
            gps = observations['gps'][0].detach().cpu().tolist()
            yaw = float(observations['compass'][0].item())
            result = act(policy, observations, *rest, **options)
            data = result.policy_info[0]
            for tag, image in [('view', rgb), ('overlay', data['annotated_rgb'])]:
                if not cv2.imwrite(str(frames / f'{index:04d}-{tag}.png'), image[:, :, ::-1]):
                    raise OSError(f'Unable to save {tag} {index}')
            meta = dict(step=index, action=int(result.actions.item()), gps=gps, compass=yaw,
                        target=data['target_object'], detected=bool(data['target_detected']))
            with open('decisions.jsonl', 'a') as f:
                print(json.dumps(meta), file=f)
            return result

        with patch.object(Ascent_Policy, 'act', observe), patch.object(VectorEnv, 'step', dispatch):
            return execute(*args, **kwargs)

    sys.argv = ['ascent.run', '--config-name=eval_ascent_mp3d.yaml', 'habitat_baselines.test_episode_count=1',
                'habitat_baselines.video_dir=video', 'hydra.run.dir=hydra', 'hydra.job.chdir=false']
    with patch.object(requests, 'post', timed_post), patch.object(runner, 'execute_exp', observed_eval):
        runpy.run_module('ascent.run', run_name='__main__')


if __name__ == '__main__':
    if sys.argv[1] == 'serve':
        serve(*sys.argv[2:])
    elif sys.argv[1:] == ['record']:
        record()
    else:
        raise SystemExit('Use the campaign driver')
