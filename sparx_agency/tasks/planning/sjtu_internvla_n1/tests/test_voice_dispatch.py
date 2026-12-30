"""CPU Hospital voice smoke: real ROS nodes, fake heads and a kinematic aircraft."""

import base64
import os
import pickle
import subprocess
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from unittest.mock import Mock

import pytest


@pytest.fixture
def control(monkeypatch) -> Callable[[str, str], None]:
    """Use an in-process DDS graph and intercept the model wire before any network I/O."""
    rclpy = pytest.importorskip("rclpy")
    import numpy as np
    if np.__version__.startswith("2."):
        pytest.skip("Run this rig with the system ROS Python (cv_bridge needs numpy 1.x)")
    executors = pytest.importorskip("rclpy.executors")
    from sparx_agency.tasks.planning.sjtu_internvla_n1.ros2.n1_policy_node import N1PolicyNode
    from sparx_agency.tasks.planning.sjtu_internvla_n1.ros2.send_instruction import send_instruction
    from sparx_agency.tasks.planning.sjtu_internvla_n1.ros2.trajectory_follower_node import TrajectoryFollowerNode
    from sparx_agency.tasks.planning.sjtu_internvla_n1.scripts import dry_run as rig

    def exercise(english: str, expected: str):
        requests = []

        def post(url, json, **_):
            data = {}
            if url.endswith("/step"):
                # Only this client's own in-memory payload; never deserialize from a socket.
                obs, = pickle.loads(base64.b64decode(json["observation"]))
                requests.append(obs["instruction"])
                assert obs["rgb"].shape[:2] == obs["depth"].shape[:2] == (600, 600)
                # A mocked S2 pixel goal with a continuous S1 curve ONLY for the expected input.
                data = (rig.reply(1, trajectory=rig.curve(), pixel_goal=(300, 300))
                        if obs["instruction"] == expected else rig.reply(0))
            return SimpleNamespace(status_code=200, json=lambda: data)

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF")
        monkeypatch.delenv("ROS_STATIC_PEERS", raising=False)
        monkeypatch.delenv("ROS_LOCALHOST_ONLY", raising=False)
        config = rig._config(1, {"topics.instruction": "/voice_smoke/instruction"})
        rclpy.init(domain_id=87, args=["--ros-args", "-p", f"config_file:={config}", "-p",
                                     "wait_for_instruction:=true", "-r",
                                     "/simple_drone/cmd_vel:=/voice_smoke/cmd_vel"])
        executor = executors.SingleThreadedExecutor()
        nodes = []

        def until(predicate, seconds=8):
            deadline = time.monotonic() + seconds
            while not predicate() and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.05)
            assert predicate(), "timed out waiting for the simulated stack"

        try:
            drone = rig.FakeDrone()
            policy = N1PolicyNode()
            policy._policy.client._session = SimpleNamespace(post=post)  # in-memory HTTP transport
            watcher = rig.Watcher(drone)
            nodes = [drone, policy, watcher, TrajectoryFollowerNode()]
            for node in nodes:
                executor.add_node(node)
            until(lambda: policy._rgb is not None and policy._pose is not None and len(watcher.samples) >= 20)
            assert requests == [] and watcher.routes == [] and drone.travelled == 0
            sender = rclpy.create_node("voice_smoke_sender")
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    sent = pool.submit(send_instruction, sender, config, english, 6.0)
                    until(sent.done)
                    sent.result()
            finally:
                sender.destroy_node()
            until(lambda: drone.travelled > 0.05 and any(r[1] > 2 for r in watcher.routes))
            assert requests and set(requests) == {expected}
            assert watcher.info["instruction"] == expected and watcher.info["from_curve"]
            print(f"Mock S2 received {expected!r}; S1 route {watcher.routes[0][1]} points; "
                  f"follower cmd_vel moved the fake drone {drone.travelled:.3f} m.")
        finally:
            executor.shutdown()
            for node in nodes:
                node.destroy_node()
            rclpy.try_shutdown()
            os.unlink(config)

    return exercise


def test_pcm_to_action_dispatch(tmp_path, monkeypatch, capsys, control):
    from scripts import hebrew_asr as cli
    from sparx_agency.core.audio.hebrew_asr import FRAME, RATE

    wav = tmp_path / "command.wav"
    with wave.open(str(wav), "wb") as writer:
        writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x01\x00" * FRAME)
    model = Mock()
    # Hebrew for "go to the room". Only acoustic inference/VAD are mocked.
    model.transcribe.return_value = ([SimpleNamespace(text="\u05ea\u05dc\u05da \u05dc\u05d7\u05d3\u05e8")], None)
    monkeypatch.setattr(cli, cli.load_recognizer.__name__, lambda _: (model, lambda block: float(any(block))))
    cli.main(["--wav", str(wav), "--device", "cpu", "--one-instruction"])
    control(capsys.readouterr().out, "Go to the room.")


@pytest.mark.skipif(not os.getenv("N1_VOICE_SMOKE_WAV"), reason="requires staged audio models and a command WAV")
def test_real_audio_to_action_dispatch(control):
    root = Path(__file__).resolve().parents[5]
    python = os.environ.get("VOICE_PYTHON", str(root / ".venv/bin/python"))
    audio = subprocess.run([python, "-m", "scripts.hebrew_asr", "--one-instruction", "--device", "cpu",
                            "--wav", os.environ["N1_VOICE_SMOKE_WAV"]], cwd=root, check=True,
                           stdout=subprocess.PIPE, text=True, timeout=120,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"))
    control(audio.stdout, os.getenv("N1_VOICE_SMOKE_EXPECTED", "Enter the hospital room."))

