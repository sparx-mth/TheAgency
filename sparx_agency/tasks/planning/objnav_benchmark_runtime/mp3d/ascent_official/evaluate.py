"""One evaluation process: upstream's trainer on the pending episodes of one scene.

Nothing that decides an action is changed. The hooks installed here are:

* the dataset keeps only the episodes still to run (ids stay upstream's);
* every finished episode is appended and fsynced to ``episodes.jsonl`` from the
  call upstream already makes to log it, which is what makes a run resumable;
* model requests skip the client lockfiles (the host serialises per model) and
  a request that cannot be served ends the process. Upstream's clients would
  answer a lost Qwen reply with "-1" and navigate on;
* no videos, which also turns off the drawing done only for them.

Run by :mod:`campaign` with the ASCENT checkout as the working directory.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

REQUEST_TIMEOUT_S = 600
METRICS = ("success", "spl", "soft_spl", "distance_to_goal", "num_steps", "target_detected", "stop_called",
           "traveled_stairs", "target_object")


def append(path, row):
    with open(path, "a") as stream:
        stream.write(json.dumps(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def scalar(value):
    return value.item() if hasattr(value, "item") else value


class Meter:
    """Requests and seconds per model route since the last finished episode."""

    def __init__(self):
        self.routes, self.since = {}, time.monotonic()

    def take(self):
        routes, wall = self.routes, time.monotonic() - self.since
        self.routes, self.since = {}, time.monotonic()
        return {k: [n, round(s, 2)] for k, (n, s) in routes.items()}, round(wall, 2)


def patch_clients(meter):
    import numpy as np
    import requests
    from model_api import qwen25_out, server_wrapper_out as wire

    session = requests.Session()

    def send(url, timeout=None, **kwargs):
        payload = {}
        for key, value in kwargs.items():
            if isinstance(value, np.ndarray):
                value = wire.image_to_str(value, quality=kwargs.get("quality", 90))
            elif isinstance(value, list) and value and all(isinstance(i, np.ndarray) for i in value):
                value = [wire.image_to_str(i, quality=kwargs.get("quality", 90)) for i in value]
            payload[key] = value
        start = time.monotonic()
        try:
            response = session.post(url, json=payload, timeout=REQUEST_TIMEOUT_S)
            response.raise_for_status()
        except Exception:
            traceback.print_exc()
            print("FATAL: model request failed: %s" % url, flush=True)
            os._exit(3)
        count, seconds = meter.routes.get(url.rsplit("/", 1)[1], (0, 0.0))
        meter.routes[url.rsplit("/", 1)[1]] = (count + 1, seconds + time.monotonic() - start)
        return response.json()

    wire._send_request = send
    wire._send_request_vlm = send
    # The model prints its own answers in the host's log; keep them with the episode that asked.
    chat = qwen25_out.Qwen2_5Client.chat

    def logged_chat(self, txt):
        answer = chat(self, txt)
        print("LLM prompt: %s" % json.dumps(txt), flush=True)
        print("LLM answer: %r" % answer, flush=True)
        return answer

    qwen25_out.Qwen2_5Client.chat = logged_chat


def patch_policy_models(meter):
    """Point the policy's two in-process networks at the host's single copies (same weights, same inputs)."""
    import requests
    import torch
    from ascent import ascent_policy, map_controller
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_official.host import pack, unpack
    from model_api import server_wrapper_out as wire

    port = os.environ["DFINE_PORT"]

    def remote(name, **arrays):
        out = wire._send_request("http://localhost:%s/%s" % (port, name),
                                 **{k: pack(v) for k, v in arrays.items()})
        return torch.from_numpy(unpack(out))  # the policy reads both results on the CPU

    def numpy(tensor):
        return tensor.detach().cpu().numpy()

    def segment(rgb, depth):
        image = numpy(rgb)
        bytes_image = image.astype("uint8")
        if not (bytes_image == image).all():
            raise ValueError("RedNet RGB input is no longer integer-valued; it cannot travel as uint8")
        return remote("rednet", rgb=bytes_image, depth=numpy(depth))

    class Places:
        def forward(self, image):
            return remote("places365", image=numpy(image))

    ascent_policy.load_rednet_model = lambda **_: segment
    map_controller.load_place365_model = lambda **_: Places()


def patch_dataset(scene, pending):
    from habitat_baselines.common import habitat_env_factory
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_official import episode_filter

    os.environ[episode_filter.SCENE_VARIABLE] = scene
    os.environ[episode_filter.EPISODES_VARIABLE] = pending
    habitat_env_factory.make_gym_from_config = episode_filter.make_gym_from_config


def patch_records(journal, meter, seed):
    from vlfm.utils import episode_stats_logger as logger

    original = logger.log_episode_stats

    def log_episode_stats(episode_id, scene_id, infos):
        try:
            cause = original(episode_id, scene_id, infos)
        except Exception as error:  # upstream counts these as "Unknown" and scores them unchanged
            cause = "Unknown (%s)" % type(error).__name__
        try:
            routes, wall = meter.take()
            row = {"scene": Path(scene_id).name.split(".")[0], "episode_id": str(episode_id), "seed": seed,
                   "failure_cause": cause, "wall_s": wall, "requests": routes,
                   "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            row.update({k: scalar(infos[k]) for k in METRICS if k in infos})
            row["success"], row["spl"] = float(row["success"]), float(row["spl"])
            append(journal, row)
        except Exception:
            traceback.print_exc()
            os._exit(4)
        print("RECORDED %s/%s success=%s spl=%.3f" % (row["scene"], episode_id, row["success"], row["spl"]), flush=True)
        return cause

    logger.log_episode_stats = log_episode_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--episodes", required=True, help="comma-separated upstream episode ids")
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--dataset", type=Path, required=True, help="the objectnav/mp3d/v1 directory")
    args = parser.parse_args()

    root = Path.cwd()
    for part in ("third_party/GroundingDINO", "third_party/MobileSAM", ""):
        sys.path.insert(0, str(root / part))
    meter = Meter()
    from ascent import run  # registers upstream's trainer, policy and hydra plugins

    patch_clients(meter)
    patch_policy_models(meter)
    patch_dataset(args.scene, args.episodes)
    patch_records(args.journal.resolve(), meter, args.seed)

    run.register_hydra_plugin(run.HabitatBaselinesConfigPlugin)
    config = run.patch_config(run.get_config("experiments/eval_ascent_mp3d.yaml", [
        "habitat.seed=%d" % args.seed,
        "habitat.dataset.content_scenes=[%s]" % args.scene,
        "habitat.dataset.data_path='%s/{split}/{split}.json.gz'" % args.dataset.resolve(),
        "habitat_baselines.eval.video_option=[]",
        "habitat_baselines.tensorboard_dir=%s" % (args.work / "tb"),
        "habitat_baselines.checkpoint_folder=%s" % (args.work / "checkpoints"),
        "habitat_baselines.video_dir=%s" % (args.work / "video"),
    ]))
    run.execute_exp(config, "eval")
    print("WORKER DONE", flush=True)


if __name__ == "__main__":
    main()
