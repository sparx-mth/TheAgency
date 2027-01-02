"""Check every input of the run before any episode is scored, and record what was found.

Run in ASCENT's own interpreter with the checkout as the working directory.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native import reference
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import MP3DProtocol, PUBLISHED_VAL


def digest(path):
    total = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            total.update(block)
    return total.hexdigest()


def check_qwen(folder):
    """Each shard against the SHA-256 the hub published for it."""
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    shards = {}
    for name in sorted(set(index["weight_map"].values())):
        published = (folder / ".cache/huggingface/download" / (name + ".metadata")).read_text().split()[1]
        shards[name] = digest(folder / name)
        if shards[name] != published:
            raise RuntimeError("Qwen2.5-7B shard %s differs from the published file" % name)
    return shards


def check_dataset(dataset, scenes_root):
    """Return ``{scene: [episode ids]}`` for the val split, refusing anything but the published 2,195."""
    episodes, files = {}, {}
    for path in sorted((dataset / "val/content").glob("*.json.gz")):
        scene = path.name.split(".")[0]
        with gzip.open(path, "rt") as stream:
            episodes[scene] = [str(i) for i in range(len(json.load(stream)["episodes"]))]
        files[path.name] = digest(path)
        for suffix in (".glb", ".navmesh"):
            if not (scenes_root / "mp3d" / scene / (scene + suffix)).is_file():
                raise RuntimeError("Missing scene asset for %s: %s" % (scene, suffix))
    published = PUBLISHED_VAL["v1"]
    if (len(episodes), sum(map(len, episodes.values()))) != (published["scenes"], published["episodes"]):
        raise RuntimeError("Not the published MP3D v1 val split: %s" % {k: len(v) for k, v in episodes.items()})
    return episodes, files


def check_conditions(root, dataset, seed):
    """The release's composed eval config must state the same benchmark this repository scores."""
    for part in ("", "third_party/vlfm", "third_party/frontier_exploration", "third_party/depth_camera_filtering"):
        sys.path.insert(0, str(root / part))
    from ascent import run

    config = run.get_config("experiments/eval_ascent_mp3d.yaml", [
        "habitat.seed=%d" % seed, "habitat.dataset.data_path='%s/{split}/{split}.json.gz'" % dataset])
    simulator, task = config.habitat.simulator, config.habitat.task
    agent = simulator.agents.main_agent
    rgb, depth = agent.sim_sensors.rgb_sensor, agent.sim_sensors.depth_sensor
    ours = MP3DProtocol(dataset_version="v1", protocol_id="mp3d_objectnav_v1", benchmark="mp3d_v1")
    pairs = {
        "max_steps": (config.habitat.environment.max_episode_steps, ours.max_steps),
        "width": (rgb.width, ours.width), "height": (rgb.height, ours.height), "hfov": (rgb.hfov, ours.hfov_deg),
        "camera_height": (rgb.position[1], ours.camera_height_m),
        "min_depth": (depth.min_depth, ours.min_depth_m), "max_depth": (depth.max_depth, ours.max_depth_m),
        "agent_height": (agent.height, ours.agent_height_m), "agent_radius": (agent.radius, ours.agent_radius_m),
        "forward_step": (simulator.forward_step_size, ours.forward_step_m),
        "turn_angle": (simulator.turn_angle, ours.turn_angle_deg),
        "tilt_angle": (task.actions.look_down.tilt_angle, ours.tilt_angle_deg),
        "success_distance": (task.measurements.success.success_distance, ours.success_distance_m),
    }
    wrong = {k: v for k, v in pairs.items() if abs(float(v[0]) - float(v[1])) > 1e-6}
    stated = {"distance_to": str(task.measurements.distance_to_goal.distance_to),
              "allow_sliding": bool(simulator.habitat_sim_v0.allow_sliding), "seed": config.habitat.seed}
    if wrong or stated != {"distance_to": "VIEW_POINTS", "allow_sliding": False, "seed": seed}:
        raise RuntimeError("Release config differs from our protocol (release, ours): %s %s" % (wrong, stated))
    return dict({k: v[0] for k, v in pairs.items()}, **stated)


def preflight(root, dataset, seed):
    os.environ.setdefault("ASCENT_VALIDATION_PROFILE", "release")
    record = {"source": reference.revisions(root), "simulator": reference.simulator_receipt(),
              "packages": reference.versions()}
    print("preflight: pinned checkout, simulator build and packages match", flush=True)
    reference.verify_files(root, reference.POLICY_WEIGHTS)
    reference.verify_model_files(root)
    record["qwen_shards"] = check_qwen(root / "pretrained_weights/Qwen2.5-7b")
    print("preflight: every model weight matches its SHA-256", flush=True)
    episodes, record["dataset_files"] = check_dataset(dataset, root / "data/scene_datasets")
    record["conditions"] = check_conditions(root, dataset, seed)
    record["gpu"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip()
    print("preflight: 2195 episodes on 11 scenes; release config matches our protocol", flush=True)
    return record, episodes
