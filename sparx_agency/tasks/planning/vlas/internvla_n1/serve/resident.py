"""Single-flight CUDA pipeline over the already verified static S1 plans."""

import numpy as np
import torch

from sparx_agency.core.planning.vlas.internvla_n1.trt import flow_matching, postprocess
from sparx_agency.core.planning.vlas.internvla_n1.trt.policy import (
    CONDITION_KEY, DENOISE_KEY, VISION_KEY, DEFAULT_SAMPLES, PREDICT_STEPS,
)


class ResidentHead:
    def __init__(self, policy):
        self.policy = policy
        self.stream = torch.cuda.Stream()
        self.contexts = {}
        self.buffers = {}
        self.calls = dict.fromkeys(policy.runners, 0)
        with torch.cuda.stream(self.stream):
            for key, runner in policy.runners.items():
                # Separate contexts leave the checked host runner usable for parity tests.
                context = runner._engine.create_execution_context()
                if context is None or len(runner.output_names) != 1:
                    raise RuntimeError(f'Invalid S1 context: {key}')
                self.contexts[key] = context
                slots = {**runner._inputs, **runner._outputs}
                buffers = self.buffers[key] = {}
                for name, slot in slots.items():
                    dtype = torch.from_numpy(np.empty((), dtype=slot['dtype'])).dtype
                    buf = torch.empty(slot['shape'], dtype=dtype, device='cuda')
                    if not context.set_tensor_address(name, buf.data_ptr()):
                        raise RuntimeError(f'Failed to bind {key}:{name}')
                    buffers[name] = buf
            self.schedule = tuple(flow_matching.schedule(policy.steps))

    def _run(self, key, **inputs):
        runner = self.policy.runners[key]
        buffers = self.buffers[key]
        if set(inputs) != set(runner.input_names):
            raise ValueError(f'Unexpected {key} inputs')
        for name, value in inputs.items():
            target = buffers[name]
            if value.shape != target.shape:
                raise ValueError(f'Bad shape for {key}:{name}: {value.shape}')
            if value is not target:
                target.copy_(value, non_blocking=True)
        if not self.contexts[key].execute_async_v3(stream_handle=self.stream.cuda_stream):
            raise RuntimeError(f'TensorRT enqueue failed: {key}')
        self.calls[key] += 1
        return buffers[runner.output_names[0]]

    @torch.inference_mode()
    def predict_actions(self, images, latent, noise=None):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            features = self._run(VISION_KEY, images=images)
            cond = self._run(CONDITION_KEY, dino_feat=features, traj_latents=latent)
            slots = self.buffers[DENOISE_KEY]
            conditioning = slots['condition']
            conditioning.copy_(cond.expand(DEFAULT_SAMPLES, -1, -1))
            shape = (DEFAULT_SAMPLES, PREDICT_STEPS, 3)
            if noise is None:
                noise = self.policy._rng.standard_normal(shape).astype(np.float32)
            if tuple(noise.shape) != shape:
                raise ValueError('Invalid trajectory noise shape')
            sample = torch.as_tensor(noise, dtype=torch.float32, device='cuda').clone()
            for sigma, next_sigma, timestep in self.schedule:
                velocity = self._run(DENOISE_KEY, latents=sample, condition=conditioning,
                                     timestep=slots['timestep'].fill_(timestep))
                # Separate multiply/add matches the FP32 reference, not a fused update.
                sample.add_(velocity.float() * (next_sigma - sigma))
            trajectories = sample.cpu().numpy()
        if not np.isfinite(trajectories).all():
            raise ValueError('Non-finite S1 candidates')
        return postprocess.action_queue(trajectories), trajectories
