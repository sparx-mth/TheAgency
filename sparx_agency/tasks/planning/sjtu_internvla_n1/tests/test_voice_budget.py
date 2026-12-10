"""No model, NVIDIA driver, Docker or ROS is needed to exercise admission."""

import os
import subprocess
from pathlib import Path

import pytest

from sparx_agency.tasks.planning.sjtu_internvla_n1.scripts import check_gpu_free as check


@pytest.mark.parametrize("stage, gpu, ram, accepted", [
    ("cold", "7614", "32000000", False), ("cold", "18000", "8000000", False),
    ("cold", "[N/A]", "32000000", False), ("cold", "18000", None, False),
    ("cold", "18000", "32000000", True), ("scene", "2000", "21000000", False),
    ("scene", "5000", "8000000", False), ("scene", "5000", "21000000", True),
])
def test_voice_budget_uses_available_not_installed_memory(monkeypatch, stage, gpu, ram, accepted):
    def smi(query, extra):
        assert query == "--query-gpu=memory.free" and extra == ["--id=0"]
        return [[gpu]]

    monkeypatch.setattr(check, "_smi", smi)
    monkeypatch.setattr(check.shutil, "which", lambda _: "nvidia-smi")
    meminfo = "MemTotal: 64000000 kB\n" + (f"MemAvailable: {ram} kB\n" if ram else "")
    monkeypatch.setattr(Path, "read_text", lambda _: meminfo)
    assert (check.main(["--voice-budget", stage]) == 0) == accepted


def test_launcher_refuses_before_side_effects(tmp_path):
    marker = tmp_path / "unexpected"
    for name in ("nvidia-smi", "docker", "curl", "pgrep", "audio"):
        script = tmp_path / name
        body = "echo 7614" if name == "nvidia-smi" else 'touch "$UNEXPECTED"; exit 1'
        script.write_text("#!/bin/sh\n" + body + "\n")
        script.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", UNEXPECTED=str(marker),
               SJTU_N1_LOG_DIR=str(tmp_path), VOICE_INPUT="mic", VOICE_PYTHON=str(tmp_path / "audio"),
               SJTU_SIM_GPU="0", SKIP_GPU_CHECK="0", SUPERVISE="0", INSTRUCTION="", RECORD_SECONDS="0")
    launch = Path(__file__).resolve().parents[1] / "scripts/run_sjtu_n1.sh"
    result = subprocess.run(["bash", str(launch), "hospital"], env=env, text=True,
                            capture_output=True, timeout=10)
    assert result.returncode != 0 and "voice run refused" in result.stderr
    assert not marker.exists()

