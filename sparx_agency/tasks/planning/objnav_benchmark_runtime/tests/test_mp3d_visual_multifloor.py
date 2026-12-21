"""MP3D multi-floor treatment selection and isolated data adapter tests."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from sparx_agency.core.planning.object_search.multifloor.settings import VisualMultiFloorSettings
from sparx_agency.core.planning.objnav.types.episode import ObjNavEpisode
from sparx_agency.tasks.planning.objnav_benchmark_runtime import gpu_plan
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import run, sharded_campaign
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services import http_rednet
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.ascent_priors import (
    convert_sheet, floor_rows, load, room_rows)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ascent_preset import (
    Detector, Masks, MAPPER, MP3D_V1, PRESETS, VerifiedModel, http_detector, http_segmenter, llm)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_mp3d_shards import FakeProcess, OpenGate


def test_no_prior_reads_and_category_train_only(tmp_path):
    assert load(None, VisualMultiFloorSettings(mode="active")) == ({}, {})
    columns = ("category", "train_floor2_1", "train_floor2_2", "train_floor3_1", "train_floor3_2",
               "train_floor3_3", "val_floor2_1")
    bed = ("bed", 40, 60, 0, 0, 0, 999)
    rows = floor_rows(iter([columns, bed, ("tv_monitor", 25, 75, 25, 70, 5, 15)]))
    assert rows["bed"] == {2: [.4, .6]} and rows["tv"][3] == [.25, .7, .05]
    for bad in (bed, ("sofa", 20, -1, 1, 1, 0, 0), ("sofa", 1, float("inf"), 1, 1, 1, 0)):
        with pytest.raises(ValueError):
            floor_rows(iter([columns, bed, bad]))
    with pytest.raises(ValueError):
        convert_sheet(tmp_path / "hm3d_floor_object_possibility.xlsx")


def test_directed_room_weights():
    links = [dict(source="couch", target="office", weight=.25), dict(source="couch", target="hall", weight=.75)]
    row = room_rows(dict(directed=True, links=links))["couch"]
    assert row["office"] == .25 and row["bedroom"] == 0 and len(row) == 10
    for invalid in (dict(directed=False, links=links), dict(directed=True, links=links * 2),
                    dict(directed=True, links=[dict(links[0], weight=1.1)])):
        with pytest.raises(ValueError):
            room_rows(invalid)


@pytest.mark.parametrize("name", run.MULTIFLOOR_PRESETS)
def test_explicit_preset_and_path_pin_the_same_identity(monkeypatch, tmp_path, name):
    class Service(Detector):
        def health(self):
            data = super().health()
            data["metadata"]["preprocessing"]["stair_threshold"] = .6
            return data

    class Red:
        def __init__(self, url, receipt, timeout_s, **kw):
            self.url, self.timeout_s = url, timeout_s
            assert receipt == tmp_path / "native-vision" / "rednet_semmap_mp3d_40.source.json"
            assert kw == {"device": "cpu", "scene": None}

        def probe(self):
            return {"model": "pinned", "device": "cpu"}

    monkeypatch.setenv("MODELS", str(tmp_path))
    monkeypatch.setattr(http_detector, "HttpDetector", Service)
    monkeypatch.setattr(http_segmenter, "HttpSegmenter", Masks)
    monkeypatch.setattr(http_rednet, "HttpRedNet", Red)
    monkeypatch.setattr(llm, "VerifiedLLMClient", VerifiedModel)
    variants = []
    for flags in (["--preset", name], ["--policy-config", str(PRESETS / (name + ".json"))]):
        args = run.parser().parse_args(flags)
        p, method = run._method(args, MP3D_V1)
        assert args.clustering_block == "cognav_cc" and args.detector_backend == "ascent" and args.seed == 17
        assert args.rednet_url == "http://127.0.0.1:18117" and args.rednet_timeout_s == 30.
        assert method["visual_multifloor"] == p.configuration()["visual_multifloor"]
        assert method["floor_change_decision"] == "visual-multifloor/v1" and not method["ground_truth_stairs"]
        assert p.stair_sam is not p.segmenter and args.ascent_priors_dir is None
        p.reset(ObjNavEpisode("test/0", "test", "mp3d", "val", "chair", MP3D_V1.camera(), MP3D_V1.actions(), 500),
                MAPPER.target_labels("chair"))
        assert p.visual_floors.active == (not name.endswith("-shadow"))
        variants.append(json.dumps(method, sort_keys=True, allow_nan=False))
    assert variants[0] == variants[1]
    assert run.parser().parse_args([]).rednet_url is None


@pytest.mark.parametrize("extra", [
    ["--standard-inputs"], ["--perception", "ground-truth"], ["--agent", "rpt_room_llm"],
    ["--policy-config", str(PRESETS / "ascent.json")], ["--detector-backend", "grounding_dino"],
    ["--clustering-block", "baseline"], ["--segmenter-model", "other.pt"],
])
def test_incompatible_selection_fails_before_services(extra):
    with pytest.raises(SystemExit):
        run.parser().parse_args(["--preset", "ascent-multifloor", *extra])


def test_explicit_gpu_only_with_matching_reservation_and_consent(tmp_path):
    env = dict(OBJNAV_REDNET="1", REDNET_DEVICE="cuda:0", LLM_VRAM_MIB="1", REDNET_VRAM_MIB="500")
    def query(command):
        return "Fake GPU, 24000, 100"
    with pytest.raises(ValueError):
        gpu_plan.plan_from_environment(env=env, run=query)
    env["ALLOW_SHARED_GPU"] = "1"
    plan = gpu_plan.plan_from_environment(env=env, run=query)
    assert plan.placement("rednet").granted_mib == 500
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(dict(asdict(plan), environment=plan.environment())))
    assert gpu_plan.replay_environment(path, env) == plan.environment()
    for edits in ({"REDNET_DEVICE": "cpu"}, {"REDNET_VRAM_MIB": "0"}, {"OBJNAV_REDNET": "0"}):
        with pytest.raises(ValueError):
            gpu_plan.replay_environment(path, dict(env, **edits))


def test_shards_forward_rednet_without_starting_services(tmp_path, monkeypatch):
    monkeypatch.setattr(sharded_campaign, "scene_episode_counts", lambda *args: {"one": 4})
    calls = []
    def popen(command, **kwargs):
        calls.append(command)
        return FakeProcess()
    flags = ["--policy-config", str(PRESETS / "ascent-multifloor.json"), "--rednet-url", "http://localhost:1234",
             "--rednet-receipt", "pin.json", "--rednet-timeout-s", "12", "--rednet-device", "cpu"]
    sharded_campaign.run_sharded_campaign(tmp_path, version="v1", episodes_dir=tmp_path, scenes_dir=tmp_path,
                                          shard_episodes=2, extra=flags, gate=OpenGate(), popen=popen,
                                          sleep=lambda s: None)
    assert len(calls) == 2
    for command in calls:
        start = command.index("--policy-config")
        assert command[start:start+len(flags)] == flags


@pytest.mark.parametrize("existing", [0, 1])
def test_shell_owns_only_the_rednet_it_launched(tmp_path, existing):
    helper = tmp_path / "fake"
    helper.write_text("""#!/bin/sh
trap 'echo terminated > "$HOME/terminated"; exit 0' TERM
echo ready > "$HOME/ready"
for i in $(seq 1 150); do sleep .02; done
""")
    helper.chmod(0o700)
    receipt = tmp_path / "pin.json"
    receipt.write_text("{}")
    script = r"""
set -eu
source "$1"
REPO="$PWD"; objnav_services_defaults
SERVICE_DIR="$2"; LOG="$2/log"; REDNET_PY="$2/fake"; REDNET_RECEIPT="$2/pin.json"
REDNET_PRIORS=none; RESOURCE_MONITOR_PID=""; SEGMENTER_PID=""; DETECTOR_PID=""; STARTED_OLLAMA=0; REDNET_PID=""
say() { printf '%s\n' "$*"; }
die() { exit 9; }
curl() { [[ "$existing" == 1 ]]; }
objnav_wait_for_url() {
  [[ "$1" == http://127.0.0.1:18117/health && "$2" == 300 ]]
  for i in {1..100}; do
    if [[ -f "$HOME/ready" ]]; then return 0; fi
    sleep .02
  done
  return 1
}
objnav_rednet_defaults
trap objnav_services_cleanup EXIT
objnav_rednet_up
printf '%s\n' "$REDNET_PID" > "$2/pid"
printf '%s\n' "${REDNET_FLAGS[@]}" > "$2/flags"
"""
    subprocess.run(["bash", "-c", script, "bash", str(PRESETS.parent / "benchmark_services.sh"), str(tmp_path)],
                   env=dict(PATH=os.environ["PATH"], HOME=str(tmp_path), existing=str(existing)),
                   check=True, timeout=5)
    assert "--rednet-receipt" in (tmp_path / "flags").read_text()
    pid = (tmp_path / "pid").read_text().strip()
    if existing:
        assert not pid and not (tmp_path / "ready").exists()
    else:
        assert pid and not Path("/proc", pid).exists() and (tmp_path / "terminated").is_file()


def test_shell_presets_reject_unbudgeted_or_contradictory_settings(tmp_path):
    launcher = PRESETS.parent / "mp3d" / "run_benchmark.sh"
    for flags in (["--preset", "ascent-multifloor"], ["--policy-config", str(PRESETS / "ascent-multifloor-shadow.json")]):
        result = subprocess.run(["bash", str(launcher), *flags, "--clustering-block", "baseline"],
                                env=dict(PATH=os.environ["PATH"], HOME=str(tmp_path), HAB_PY=sys.executable),
                                capture_output=True, text=True)
        assert result.returncode and "matching pinned partition" in result.stderr
