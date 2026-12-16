import json
from pathlib import Path

import pytest

from sparx_agency.core.planning.exploration.frontier_partitions import PARTITIONS
from sparx_agency.core.mapping.detection.ascent import PICTURE_RETRY
from sparx_agency.core.mapping.detection.ascent_releases import RELEASES
from sparx_agency.core.mapping.detection.ascent_vocabulary import AGREEMENT_IOU, BENCH_QUERY, CAPTION
from sparx_agency.core.planning.object_search.closing.ascent_closing import AscentClosing
from sparx_agency.core.planning.object_search.closing.ascent_observation import AscentPerception
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.core.planning.objnav.types.episode import ObjNavEpisode
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.entrypoint import method_defaults
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import MP3D_V1
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.run import parser
from sparx_agency.tasks.planning.objnav_benchmark_runtime.policy_factory import build_policy
from sparx_agency.tasks.planning.objnav_benchmark_runtime.preset_services import check_ascent_services
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services import http_detector, http_segmenter, llm
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ground_truth_filter_scope import (
    ServiceDetector, ServiceSegmenter, VerifiedModel)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ground_truth_perception import arguments


PRESETS = Path(__file__).resolve().parents[1] / "presets"
MAPPER = mp3d_label_mapper()


def test_mp3d_default_uses_complete_ascent_preset():
    args = parser().parse_args([])
    assert args.detector_backend == "ascent"
    assert args.policy_config == PRESETS / "ascent.json"
    assert json.loads(args.policy_config.read_text()) == {"segmentation": True, "target_closing": {"method": "ascent"}}
    assert args.segmenter_url == "http://127.0.0.1:18096"


@pytest.mark.parametrize("flags", [["--perception", "ground-truth"], ["--agent", "falcon-yolo"],
                                   ["--detector-backend", "yolo_world"], ["--agent", "stop"]])
def test_mp3d_ascent_is_not_forced(flags):
    args = parser().parse_args(flags)
    assert args.detector_backend == "yolo_world"
    assert args.policy_config is None and args.segmenter_url is None


def test_mp3d_explicit_ascent_ablation_is_preserved():
    config = PRESETS / "ascent-legacy-closing.json"
    args = parser().parse_args(["--detector-backend", "ascent", "--policy-config", str(config)])
    assert args.policy_config == config


class Detector(ServiceDetector):
    caption = CAPTION + " stair ."
    backbone = "Swin-T OGC"

    def health(self):
        return {"metadata": {"backend": "ascent", "checkpoint_sha256": "test",
                             "components": {k: {"checkpoint_files": {v.filename: v.sha256}, "checkpoint_sha256": v.sha256,
                                                "checkpoint_source": v.receipt()} for k, v in RELEASES.items()},
                             "preprocessing": {"caption": self.caption, "picture_retry": PICTURE_RETRY,
                                               "open_vocab": {"captions": [self.caption],
                                 "backbone": self.backbone, "box_threshold": 0.35, "text_threshold": 0.25}},
                             "detector_config": {"conf_thresh": 0.4, "closed": {"conf_thresh": 0.8},
                                                 "open_vocab_backend": "grounding_dino",
                                                 "open_vocab_config": {"conf_thresh": 0.4}}}}


class Masks(ServiceSegmenter):
    digest = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"

    def health(self):
        return {"model": "mobile_sam.pt", "metadata": {"checkpoint_sha256": self.digest}}


def build(name, backend="ascent"):
    args = arguments(agent="rpt", perception="service", detector_backend=backend,
                     policy_config=PRESETS / (name + ".json"), segmenter_url="http://localhost:2")
    return build_policy(args, MAPPER, defaults=method_defaults(MP3D_V1))


@pytest.fixture
def services(monkeypatch):
    monkeypatch.setattr(http_detector, "HttpDetector", Detector)
    monkeypatch.setattr(http_segmenter, "HttpSegmenter", Masks)
    monkeypatch.setattr(llm, "VerifiedLLMClient", VerifiedModel)


def test_default_mp3d_policy_uses_fixed698_profile(services, monkeypatch):
    for key in ("LLM_MODEL", "LLM_NUM_CTX", "OLLAMA_CONTEXT_LENGTH"):
        monkeypatch.delenv(key, raising=False)
    args = parser().parse_args([])
    policy, info = build_policy(args, MAPPER, defaults=method_defaults(MP3D_V1))
    policy.reset(ObjNavEpisode("test/0", "test", "mp3d", "val", "chair", MP3D_V1.camera(), MP3D_V1.actions(), 500),
                 MAPPER.target_labels("chair"))
    assert isinstance(policy.perception, AscentPerception)
    assert isinstance(policy.closing, AscentClosing)
    assert policy.settings.frontier_lifecycle.partition == "cognav_cc"
    assert policy.closing.verifier.client is policy.vlm_client
    assert info["llm"]["model"] == "qwen3-vl:8b-instruct"
    assert info["llm"]["num_ctx"] == 8192
    assert info["llm"]["seed"] == args.seed == 17


@pytest.mark.parametrize("block", [None, *PARTITIONS])
def test_mp3d_launcher_keeps_ascent_when_selecting_clustering(services, block):
    flags = ["--detector-backend", "ascent", "--policy-config", str(PRESETS / "ascent.json"),
             "--segmentation", "--segmenter-url", "http://localhost:2", "--segmenter-model", "mobile_sam.pt"]
    if block is not None:
        flags.extend(["--clustering-block", block])
    policy, _ = build_policy(parser().parse_args(flags), MAPPER, defaults=method_defaults(MP3D_V1))
    policy.reset(ObjNavEpisode("test/0", "test", "mp3d", "val", "chair", MP3D_V1.camera(), MP3D_V1.actions(), 500),
                 MAPPER.target_labels("chair"))
    assert policy.settings.frontier_lifecycle.partition == (block or "cognav_cc")
    assert policy.settings.segmentation
    assert isinstance(policy.perception, AscentPerception)
    assert isinstance(policy.closing, AscentClosing)


def test_fixed698_defaults_allow_explicit_overrides(services, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "qwen2.5vl:7b")
    monkeypatch.setenv("LLM_NUM_CTX", "4096")
    args = parser().parse_args(["--seed", "0"])
    _, info = build_policy(args, MAPPER, defaults=method_defaults(MP3D_V1))
    assert info["llm"]["model"] == "qwen2.5vl:7b"
    assert info["llm"]["num_ctx"] == 4096
    assert info["llm"]["seed"] == 0


@pytest.mark.parametrize("name,closing", [("ascent", "ascent"), ("ascent-legacy-closing", "legacy")])
def test_record_and_real_reset_agree_on_perception_and_closing(services, name, closing):
    policy, info = build(name)
    policy.reset(ObjNavEpisode("test/0", "test", "mp3d", "val", "chair", MP3D_V1.camera(), MP3D_V1.actions(), 500),
                 MAPPER.target_labels("chair"))
    assert isinstance(policy.perception, AscentPerception)
    assert info["target_closing"]["method"] == closing
    assert info["ascent_perception"]["caption"] == Detector.caption
    assert ("ascent_closing" in info) == (closing == "ascent")
    if closing == "ascent":
        assert isinstance(policy.closing, AscentClosing)
        assert policy.closing.verifier.client is policy.vlm_client
    else:
        assert type(policy.closing).__name__ == "TargetClosing"


def test_ordinary_closed_open_cannot_masquerade_as_ascent(services, monkeypatch):
    for arm in ("ascent", "ascent-legacy-closing"):
        with pytest.raises(ValueError, match="requires the ascent detector"):
            build(arm, "closed_open")
    monkeypatch.setattr(Detector, "caption", "chair .")
    with pytest.raises(RuntimeError, match="fixed MP3D caption"):
        build("ascent")


def test_comparison_files_still_select_only_the_original_methods():
    for name, method in (("pigeon", "pigeon"), ("pigeon-legacy-closing", "legacy")):
        assert json.loads((PRESETS / (name + ".json")).read_text()) == {
            "segmentation": True, "target_closing": {"method": method}}


def test_caption_and_filenames_do_not_prove_checkpoint_parity(services, monkeypatch):
    monkeypatch.setattr(Detector, "backbone", "Swin-B")
    with pytest.raises(RuntimeError, match="Swin-T OGC"):
        build("ascent")
    monkeypatch.setattr(Detector, "backbone", "Swin-T OGC")
    monkeypatch.setattr(Masks, "digest", "other checkpoint")
    with pytest.raises(RuntimeError, match="MobileSAM"):
        build("ascent")


def test_mismatched_agreement_service_cannot_be_silently_reused(monkeypatch):
    """Pin optional secondary inference as part of method identity. O(1)."""
    identity = {'detector': Detector('local', ()).health(), 'segmenter': Masks('local').health()}
    monkeypatch.setenv('MP3D_ASCENT_AGREEMENT', 'both')
    with pytest.raises(RuntimeError, match='agreement'):
        check_ascent_services(identity, .4)
    prep = identity['detector']['metadata']['preprocessing']
    prep.update(agreement='both', agreement_iou=AGREEMENT_IOU, bench_query=list(BENCH_QUERY))
    assert check_ascent_services(identity, .4) == .4
    monkeypatch.delenv('MP3D_ASCENT_AGREEMENT')
    with pytest.raises(RuntimeError, match='agreement'):
        check_ascent_services(identity, .4)


def test_old_native_detector_is_not_the_treatment():
    identity = {"detector": Detector("local", ()).health(), "segmenter": Masks("local").health()}
    del identity["detector"]["metadata"]["preprocessing"]["picture_retry"]
    with pytest.raises(RuntimeError, match="scoped picture retry"):
        check_ascent_services(identity, 0.4)


@pytest.mark.parametrize("name", RELEASES)
@pytest.mark.parametrize("difference", ["format", "bytes", "source", "code"])
def test_native_service_requires_original_artifact_and_provenance(name, difference):
    identity = {"detector": Detector("local", ()).health(), "segmenter": Masks("local").health()}
    component = identity["detector"]["metadata"]["components"][name]
    release = RELEASES[name]
    if difference == "format":
        component["checkpoint_files"] = {"model.safetensors": release.sha256}
    elif difference == "bytes":
        component["checkpoint_files"][release.filename] = "different bytes"
    elif difference == "source":
        component["checkpoint_source"]["url"] = "https://example.org/" + release.filename
    else:
        component["checkpoint_source"]["commit"] = "another native revision"
    with pytest.raises(RuntimeError, match=release.filename):
        check_ascent_services(identity, 0.4)
