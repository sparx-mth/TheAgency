"""Compare CUDA-resident deployment against the gated host runner, not new plans."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from ...serve.laptop import InternVLAN1System1TRT, selected_plans
from ..adapter import InternVLAN1System1Adapter


def compare(directory, steps):
    import torch
    from ...serve.resident import ResidentHead

    host = InternVLAN1System1TRT(directory, steps=steps)
    gpu = ResidentHead(host)
    samples = InternVLAN1System1Adapter(steps=steps).scenarios(16)
    timings = {'host': [], 'resident': []}
    maximum = 0.0
    for i in range(4 + 3 * len(samples)):
        case = samples[i % len(samples)]
        rgb, latent, noise = (case[k] for k in ('images', 'traj_latents', 'noise'))
        images = torch.from_numpy(rgb)
        conditioning = torch.from_numpy(latent).cuda()
        calls = [('host', lambda: host.predict_actions(rgb, conditioning.cpu().numpy(), noise)),
                 ('resident', lambda: gpu.predict_actions(images, conditioning, noise))]
        results = {}
        for key, run in calls[::1 if i % 2 else -1]:
            start = time.perf_counter()
            results[key] = run()
            if i >= 4:
                timings[key].append(1000 * (time.perf_counter() - start))
        expected, actual = results['host'], results['resident']
        np.testing.assert_array_equal(expected[0], actual[0])
        np.testing.assert_allclose(expected[1], actual[1], atol=1e-5, rtol=1e-5, equal_nan=False)
        maximum = max(maximum, float(np.max(np.abs(expected[1] - actual[1]))))
    return dict(steps=steps, max_abs=maximum, calls=gpu.calls,
                ms={k: dict(zip(('p50', 'p99'), np.percentile(v, [50, 99]))) for k, v in timings.items()})


if __name__ == '__main__':
    import tensorrt as trt
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine-dir', type=Path, required=True)
    args = parser.parse_args()
    major, minor = torch.cuda.get_device_capability()
    identity = (torch.cuda.get_device_name(), 10 * major + minor, trt.__version__)
    plans = selected_plans(args.engine_dir, identity)
    print(json.dumps([compare(plans, n) for n in (10, 8)], indent=2))
