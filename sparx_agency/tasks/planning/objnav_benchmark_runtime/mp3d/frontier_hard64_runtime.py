"""Inference admission and scene execution shared by the MP3D hard-64 frontier study arms."""
import json
import os
from pathlib import Path
import subprocess
import sys

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.campaign import scene_command
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save


def admit_service(root, tag, gpu_port, *, panels=3, expected=None):
    port = rt.PORT if gpu_port is None else gpu_port
    if not 1 <= port <= 65535:
        raise ValueError('invalid loopback Ollama port')
    digest = rt.tag_digest(tag, port=port)
    identity = dict(model=dict(name=tag, digest=digest), server=rt.api('/api/version', port=port))
    service = dict(LLM_BASE_URL=f'http://127.0.0.1:{port}', LLM_MODEL=tag, LLM_BACKEND='ollama',
                   LLM_SEED='17', LLM_TEMPERATURE='0', LLM_NUM_CTX='4096', LLM_MAX_TOKENS='32')
    if gpu_port is not None:
        if any(m['name'] != tag for m in rt.api('/api/ps', port=port)['models']):
            raise RuntimeError('another model is resident; refusing to evict it')
        service['LLM_NUM_GPU'] = '-1'
        src = root/'src-candidate'
        env = dict(os.environ, PYTHONPATH=str(src), OLLAMA_NUM_PARALLEL='1', **service)
        subprocess.run([sys.executable, '-m', rt.__name__, '--image-probe', str(panels)], cwd=src, env=env, check=True)
        model = rt.resident_gpu_model(tag, digest, port=port)
        identity['placement'] = dict(backend='gpu', port=port, bytes=model['size'], vram_bytes=model['size_vram'])
    if expected is not None and identity != expected:
        raise ValueError('GPU service, model or placement differs from the completed reference')
    receipt = root/'admission.json'
    if receipt.exists() and read(receipt) != identity:
        raise ValueError('private model or server changed on resume')
    save(receipt, identity)
    return service, port, digest


def check_frontier_responses(journal):
    """Do not compare a fallback-only episode as though a functioning VLM scored its frontiers."""
    with journal.open() as stream:
        for line in stream:
            row = json.loads(line)
            policy = row['agent_info']['policy']
            calls = policy['frontier_search']['calls']
            failures = policy['exploration_fallback']['stats'].get('frontier_vlm_failures', 0)
            if failures and failures == calls:
                raise RuntimeError(f"{row['episode_id']}: all {calls} VLM requests failed in {journal}")


def run_scene(root, config, arm, scene, ids, admission, *, locked_worker=None):
    service, port, digest = admission
    profile, dest = root/(arm+'.json'), root/arm/scene
    if read(profile) != {'frontier_lifecycle': config['profiles'][arm]} or rt.tag_digest(config['tag'], port=port) != digest:
        raise ValueError('changed treatment or VLM')
    if not (dest/'summary.json').is_file():
        src = root/('src-'+config['arm_sources'][arm])
        env = dict(os.environ, PYTHONPATH=str(src), OBJNAV_REPO=str(src), **service)
        for name in ('LLM_ANSWERS_REPLAY', 'LLM_ANSWERS_RECORD'):
            env.pop(name, None)
        extra = ['--seed', '17', '--agent', 'rpt', '--perception', 'ground-truth', '--validate-starts',
                 '--software-render', '--record-log-only', '--policy-config', str(profile)]
        if (dest/'run.json').is_file():
            extra.append('--resume')
        data = Path.home()/'datasets'
        cmd = scene_command(scene, dest, version='v1', episodes_dir=data/'objectnav/mp3d/v1/val',
                            scenes_dir=data/'scene_datasets', episode_ids=ids, extra=extra)
        if locked_worker is not None:
            cmd[2:3] = locked_worker  # python -m <locked entrypoint> <config lock> <normal scene arguments>
        print(f'{scene}: {arm}, {len(ids)} starts', flush=True)
        subprocess.run(cmd, cwd=src, env=env, check=True)
        if service.get('LLM_NUM_GPU') == '-1':
            rt.resident_gpu_model(config['tag'], digest, port=port)
    if not (dest/'summary.json').is_file():
        raise ValueError('worker did not finalize scene: ' + str(dest))
    check_frontier_responses(dest/'episodes.jsonl')
