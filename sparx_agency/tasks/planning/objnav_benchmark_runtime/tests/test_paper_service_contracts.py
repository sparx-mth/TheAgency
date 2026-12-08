from dataclasses import asdict
import subprocess

import pytest

from sparx_agency.core.mapping.detection.pigeon import PigeonDetectorConfig
from sparx_agency.core.planning.objnav.types.episode import ObjNavEpisode
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import Verdict
from sparx_agency.tasks.mapping.scene_graph.serve.provision_pigeon import YOLOV7_COMMIT, YOLOV7_E6E
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ascent_preset import (
    MAPPER, MP3D_V1, PRESETS, Masks, ServiceDetector, build, http_detector, http_segmenter, llm)


@pytest.mark.parametrize("preset", ["pigeon", "ascent", "pigeon-legacy-closing", "ascent-legacy-closing"])
def test_preset_refuses_replicas_before_provisioning(preset):
    launcher = PRESETS.parent / "mp3d" / "run_benchmark.sh"
    result = subprocess.run(["bash", str(launcher), "--preset", preset, "--llm-servers", "2"], capture_output=True, text=True)
    assert result.returncode and "shares one VLM" in result.stderr


def test_scene_never_silently_ignores_campaign_ids_file():
    launcher = PRESETS.parent / "mp3d" / "run_benchmark.sh"
    result = subprocess.run(["bash", str(launcher), "--scene", "scene", "--episode-ids-file", "ids.json"],
                            capture_output=True, text=True)
    assert result.returncode and "campaigns only" in result.stderr


class PigeonService(ServiceDetector):
    recheck_available = True

    def health(self):
        cfg = PigeonDetectorConfig()
        components = {"yolov7": {"checkpoint_sha256": YOLOV7_E6E["sha256"]},
                      "yolov7_source": {"checkpoint_source": {"commit": YOLOV7_COMMIT}},
                      "owlv2": {"checkpoint_files": {"model.safetensors":
                          "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7"}}}
        return {"metadata": {"backend": "pigeon", "components": components,
                             "detector_config": dict(asdict(cfg), conf_thresh=cfg.conf_thresh)}}

    def recheck(self, *args):
        return []


@pytest.mark.parametrize("arm", ["pigeon", "pigeon-legacy-closing"])
def test_pigeon_arms_record_and_send_identical_episode_scopes(monkeypatch, arm):
    class Model(Verdict):
        def health(self):
            return {"model": "vlm", "digest": "test"}

    monkeypatch.setattr(http_detector, "HttpDetector", PigeonService)
    monkeypatch.setattr(http_segmenter, "HttpSegmenter", Masks)
    monkeypatch.setattr(llm, "VerifiedLLMClient", lambda client: Model())
    policy, info = build(arm, "pigeon")
    for category in MAPPER.categories():
        policy.reset(ObjNavEpisode("test/0", "test", "mp3d", "val", category, MP3D_V1.camera(), MP3D_V1.actions(), 500),
                     MAPPER.target_labels(category))
        assert tuple(info["episode_detector_prompts"][category]) == policy.detector.prompts
        assert policy.perception._deduplicated((1, 1)) == (1, 1)
        assert len(set(policy.detector.prompts) - {"stairs", "staircase"}) == 1
    assert (policy.closing.method if arm == "pigeon" else type(policy.closing).__name__) == (
        "pigeon" if arm == "pigeon" else "TargetClosing")
