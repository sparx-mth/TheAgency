"""Serve InternNav with selected TRT S1 and laptop NF4 or RTX 4090 BF16 S2."""

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from sparx_agency.core.planning.vlas.internvla_n1.trt.policy import (
    CONDITION_KEY, DENOISE_KEY, VISION_KEY, InternVLAN1System1TRT,
)
from sparx_agency.core.planning.vlas.internvla_n1.trt.postprocess import mean_path


def selected_plans(directory, runtime=None):
    """Require the blessed plan AND its build metadata before loading any GPU weights."""
    directory = Path(directory).resolve(strict=True)
    selection = json.loads((directory / 'selected.json').read_text())['engines']
    for key in (VISION_KEY, CONDITION_KEY, DENOISE_KEY):
        plan = (directory / selection[key]).resolve(strict=True)
        if plan.parent != directory or not plan.stat().st_size:
            raise ValueError(f'Invalid selected plan for {key}: {plan}')
        meta = json.loads(Path(str(plan) + '.json').read_text())
        if meta['engine_key'] != key or not meta['trt_version'] or not meta['sm']:
            raise ValueError(f'Missing build identity for {plan}')
        if runtime and (meta.get('gpu_name'), meta['sm'], meta['trt_version']) != runtime:
            raise ValueError(f'Rebuild {plan} for {runtime}')
        if runtime:
            precision = meta.get('precision')
            if not precision or (key == CONDITION_KEY and precision != 'fp32'):
                raise ValueError(f'Invalid precision for {plan}; conditioning must stay FP32')
            verified = meta.get('verification', {}).get('verified') is True
            print(f'[TRT] {key} {runtime} {precision} precision_verified={verified}', flush=True)
    return directory


def measured_steps(report):
    if report is None:
        return 10
    rows = {r['steps']: r for r in json.loads(report.read_text())}
    base, trial = rows[10], rows[8]
    if base['passed'] is not True:
        raise ValueError('10-step baseline failed; rebuild and validate the selected plans')
    # The adapter gates actions, but this demo flies the curve. Limit mean endpoint
    # error to two centimetres and relative trajectory error to two percent too.
    if (trial['passed'] is True and 0 <= trial['metrics']['endpoint_err_m'] <= 0.02
            and 0 <= trial['metrics']['traj_rel_l2'] <= 0.02
            and 0 < trial['p50_ms'] < base['p50_ms']
            and 0 < trial['p99_ms'] <= base['p99_ms']):
        return 8
    return 10


def _host_lookup(table):
    """Move an untied input embedding to RAM; transfer only the selected rows, unchanged."""
    import torch

    class HostLookup(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = table.cpu()

        def forward(self, ids):
            return self.table(ids.cpu()).to(ids.device)

    return HostLookup()


def install_fast_head(agent, directory, workstation=False, steps=10):
    """Replace S1 on this instance only; leave S2 latents, cadence and discrete turns alone."""
    import torch
    from internnav.model.utils.vln_utils import S1Output

    model = agent.policy.model
    if not (model.get_system1_type() == 'nextdit_async'
            and agent.policy.continuous_traj and agent.mode == 'partial_async'):
        raise ValueError('Expected nextdit_async, partial_async and continuous trajectories')
    trunk = model.get_model()
    if workstation:
        if (getattr(model, 'is_loaded_in_4bit', False) or model.dtype != torch.bfloat16
                or getattr(model.config, '_attn_implementation', None) != 'flash_attention_2'
                or any(not p.is_cuda for p in model.parameters())):
            raise ValueError('4090 requires GPU-resident BF16 and FlashAttention 2')
    else:
        if not model.is_loaded_in_4bit:
            raise ValueError('Laptop profile requires NF4')
        if model.config.tie_word_embeddings or trunk.embed_tokens.weight is model.lm_head.weight:
            raise ValueError('Cannot move a shared input/output embedding to RAM')
        trunk.embed_tokens = _host_lookup(trunk.embed_tokens)
    # Do NOT remove latent_queries: S2 uses it to produce the real conditioning tensor.
    for name in ('traj_dit', 'action_encoder', 'action_decoder', 'cond_projector', 'rgb_model',
                 'memory_encoder', 'rgb_resampler'):
        delattr(trunk, name)
    torch.cuda.empty_cache()
    engines = InternVLAN1System1TRT(directory, steps=steps)
    resident = None
    if workstation and os.environ.get('N1_RESIDENT_S1') == '1':
        from .resident import ResidentHead
        resident = ResidentHead(engines)
        agent.rgb_only_trt = True
    print(f'[S1] TensorRT, {steps} steps; [S2] {model.dtype}, '
          f'attention={getattr(model.config, "_attn_implementation", None)}', flush=True)

    def step(rgb, depth, latent):
        started = time.monotonic()
        if resident is not None:
            actions, candidates = resident.predict_actions(rgb, latent)
        else:
            images = rgb.detach().to(device='cpu', dtype=torch.float32).numpy()
            conditioning = latent.detach().to(device='cpu', dtype=torch.float32).numpy()
            actions, candidates = engines.predict_actions(images, conditioning)
        path = mean_path(candidates)
        if not np.isfinite(path).all():
            raise ValueError('Non-finite TensorRT trajectory; refusing dispatch')
        agent._last_s1_ms = 1000 * (time.monotonic() - started)
        agent.trt_executed = True
        if resident is not None:
            print('[TRT enqueue totals]', resident.calls, flush=True)
        return S1Output(idx=actions, trajectory=path)

    agent.policy.s1_step_latent = step


def _exercise_heads(agent):
    """Exercise the full history prefill, real latent generation and TRT before allowing Gazebo."""
    import torch
    from PIL import Image

    policy = agent.policy
    # Use the same processor, history size and model methods as the flying agent. Include a
    # full-size look-down view (larger than the resized history), and the 128-token decode budget.
    history = [Image.new('RGB', (policy.resize_w, policy.resize_h)) for _ in range(policy.num_history + 1)]
    images = history + [Image.new('RGB', (agent._model_settings.width, agent._model_settings.height))]
    content = [{'type': 'image', 'image': im} for im in images]
    content.append({'type': 'text', 'text': 'Find the door. Give the coordinates of the next waypoint.'})
    text = policy.processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                                add_generation_prompt=True)
    inputs = policy.processor(text=[text], images=images, return_tensors='pt').to(agent.device)
    with torch.inference_mode():
        reuse = (getattr(agent, 'rgb_only_trt', False) and
                 'visual_features' in inspect.signature(policy.model.generate_latents).parameters)
        features = []
        if reuse:
            hook = policy.model.visual.register_forward_hook(lambda _m, _args, out: features.append(out))
        try:
            ids = policy.model.generate(**inputs, max_new_tokens=128, do_sample=False, use_cache=True)
        finally:
            if reuse:
                hook.remove()
        latent = policy.model.generate_latents(ids, inputs.pixel_values, inputs.image_grid_thw)
        if reuse:
            if len(features) != 1:
                raise RuntimeError('Expected one visual prefill per decision')
            cached = policy.model.generate_latents(ids, inputs.pixel_values, inputs.image_grid_thw,
                                                   visual_features=features[0])
            torch.testing.assert_close(cached, latent, rtol=0, atol=0)
            print('[prewarm] Visual prefill reuse: exact latent parity', flush=True)
        result = policy.s1_step_latent(torch.zeros(1, 2, 224, 224, 3), None, latent)
    if np.shape(result.trajectory) != (33, 2):
        raise RuntimeError('TRT warmup returned the wrong curve shape')
    print('[prewarm] Real S2 latent -> TRT S1: 33-point curve (synthetic input, NOT a flight decision)', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, required=True)
    parser.add_argument('--engine-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8087)
    parser.add_argument('--rtx4090', action='store_true')
    parser.add_argument('--step-report', type=Path)
    args = parser.parse_args(argv)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        parser.error('Requires CUDA_VISIBLE_DEVICES=0')
    import torch
    runtime = None
    if args.rtx4090:
        import tensorrt as trt
        name = torch.cuda.get_device_name(0)
        if (os.environ.get('INTERNVLA_N1_4BIT') or name != 'NVIDIA GeForce RTX 4090'
                or torch.cuda.get_device_capability(0) != (8, 9)):
            parser.error('Requires desktop RTX 4090 and unset INTERNVLA_N1_4BIT')
        runtime = (name, 89, trt.__version__)
    elif os.environ.get('INTERNVLA_N1_4BIT') != '1' or args.step_report:
        parser.error('Laptop requires INTERNVLA_N1_4BIT=1 and stock step count')
    steps = measured_steps(args.step_report)
    directory = selected_plans(args.engine_dir, runtime)
    os.chdir(args.checkout)
    sys.path[:0] = [os.getcwd(), str(Path.cwd() / 'third_party/diffusion-policy')]

    from fastapi import HTTPException
    from internnav.agent.internvla_n1_agent import InternVLAN1Agent
    from internnav.configs.agent import InitRequest
    from internnav.utils import AgentServer

    # Reserve space OUTSIDE Torch's allocator for the driver, TRT contexts, and a safety margin.
    # Exhausting the cap fails the model init rather than consuming the desktop's last memory.
    free, total = torch.cuda.mem_get_info()
    ceiling = free - 2048 * 2**20 if args.rtx4090 else min(6200 * 2**20, free - 1024 * 2**20)
    if ceiling <= 0:
        raise RuntimeError('No CUDA allocator headroom')
    torch.cuda.set_per_process_memory_fraction(ceiling / total, 0)

    class LaptopAgent(InternVLAN1Agent):
        def step(self, obs):
            started = time.monotonic()
            self.trt_executed = False
            reply = super().step(obs)
            if self.trt_executed:
                reply[0]['s1_backend'] = 'tensorrt'
            else:
                reply[0]['s1_ms'] = None
            print('[decision]', json.dumps(dict(t=time.time(), wall_ms=(time.monotonic()-started)*1000,
                                                s1_ms=reply[0]['s1_ms'], s2_ms=reply[0]['s2_ms'])), flush=True)
            return reply

    class LaptopServer(AgentServer):
        attempted = False

        async def init_agent(self, request: InitRequest):
            cfg = request.agent_config
            if cfg.model_name != 'internvla_n1' or self.attempted:
                raise HTTPException(409, 'Laptop server permits only one N1 agent')
            self.attempted = True
            agent = LaptopAgent(cfg)
            install_fast_head(agent, directory, args.rtx4090, steps)
            _exercise_heads(agent)
            agent.reset()
            self.agent_instances[cfg.model_name] = agent
            return {'status': 'success', 'agent_name': cfg.model_name}

    server = LaptopServer('127.0.0.1', args.port)
    server.run()


if __name__ == '__main__':
    main()


