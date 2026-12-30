import json
from pathlib import Path

import pytest

from sparx_agency.core.planning.exploration.frontier_partitions import PARTITIONS
from sparx_agency.core.mapping.detection.ascent_releases import RELEASES
from sparx_agency.core.mapping.detection.ascent_vocabulary import CAPTION
from sparx_agency.core.planning.object_search.closing.ascent_handoff import AscentClosing, AscentPerception
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.core.planning.objnav.types.episode import ObjNavEpisode
from sparx_agency.tasks.mapping.scene_graph.serve.native_mobile_sam import MOBILE_REV
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.entrypoint import method_defaults
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native import pipeline, serve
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
    assert args.segmenter_url is None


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


@pytest.mark.parametrize('name', ['ascent.json', 'ascent-legacy-closing.json'])
def test_builtin_policy_paths_also_select_the_native_runtime(name):
    args = parser().parse_args(['--policy-config', str(PRESETS / name)])
    assert args.detector_backend == 'ascent' and args.policy_config == PRESETS / name


class NativeHost:
    caption = CAPTION + " stair ."
    backbone = "Swin-T OGC"
    profile = 'release'

    def __init__(self, args, *, legacy=False, ground_truth=None):
        self.legacy, self.url, self.ground_truth = legacy, args.detector_url, ground_truth
        self.ground_truth_semantics = ground_truth is not None
        self.receipt = {'packages': {'profile': self.profile}}

    def reset(self, episode):
        self.episode = episode

    def health(self):
        host = serve.identity(Path('reference'), {'MobileSAM': MOBILE_REV}, self.receipt['packages'],
                              'cuda:0', 'cuda:0', 'test-operator')
        prep = host['detector']['metadata']['preprocessing']
        prep['caption'] = self.caption
        prep['open_vocab']['backbone'] = self.backbone
        host['segmenter']['metadata']['checkpoint_sha256'] = Masks.digest
        return host


class Masks(ServiceSegmenter):
    digest = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"

    def health(self):
        return {"model": "mobile_sam.pt", "metadata": {"checkpoint_sha256": self.digest}}


def build(name, backend="ascent"):
    args = arguments(agent="rpt", perception="service", detector_backend=backend,
                     policy_config=PRESETS / (name + ".json"),
                     segmenter_url=None if backend == 'ascent' else "http://localhost:2")
    return build_policy(args, MAPPER, defaults=method_defaults(MP3D_V1))


@pytest.fixture
def services(monkeypatch):
    monkeypatch.setattr(pipeline, 'NativePipeline', NativeHost)
    monkeypatch.setattr(llm, "VerifiedLLMClient", VerifiedModel)


def test_custom_search_settings_cannot_silently_replace_or_tune_native_targets(services, tmp_path):
    policy_file = tmp_path / 'search.json'
    args = parser().parse_args(['--detector-backend', 'ascent', '--policy-config', str(policy_file)])
    policy_file.write_text(json.dumps({'frontier_lifecycle': {'partition': 'baseline'}}))
    policy, _ = build_policy(args, MAPPER, defaults=method_defaults(MP3D_V1))
    assert policy.native_closing and policy.settings.segmentation
    assert policy.settings.frontier_lifecycle.partition == 'baseline'
    policy_file.write_text(json.dumps({'target_closing': {'confidence': .97}}))
    with pytest.raises(ValueError, match='tuning overrides'):
        build_policy(args, MAPPER, defaults=method_defaults(MP3D_V1))


def test_default_mp3d_policy_shares_blip(services, monkeypatch):
    for key in ("LLM_MODEL", "LLM_NUM_CTX", "OLLAMA_CONTEXT_LENGTH"):
        monkeypatch.delenv(key, raising=False)
    args = parser().parse_args([])
    policy, info = build_policy(args, MAPPER, defaults=method_defaults(MP3D_V1))
    policy.reset(ObjNavEpisode("test/0", "test", "mp3d", "val", "chair", MP3D_V1.camera(), MP3D_V1.actions(), 500),
                 MAPPER.target_labels("chair"))
    assert isinstance(policy.perception, AscentPerception)
    assert isinstance(policy.closing, AscentClosing)
    assert policy.settings.frontier_lifecycle.partition == "cognav_cc"
    assert policy.perception.pipeline is policy.ascent
    assert info['ascent_closing']['verification'] == 'BLIP-2 pretrain ITC'
    assert info['ascent_closing']['score_lag'] == 1
    assert info['detector_url'] == info['segmenter_url'] == args.detector_url
    assert info['episode_detector_prompts']['chair'] == ['chair']
    assert info['episode_detector_prompts']['stool'] == ['stool']
    assert policy.vlm_client is policy.ascent
    assert info['llm']['model'] == pipeline.FRONTIER_MODEL
    assert info['llm']['base_url'] == info['detector_url']
    assert args.seed == 17


@pytest.mark.parametrize("block", [None, *PARTITIONS])
def test_mp3d_launcher_keeps_ascent_when_selecting_clustering(services, block):
    flags = ["--detector-backend", "ascent", "--policy-config", str(PRESETS / "ascent.json"),
             "--segmentation"]
    if block is not None:
        flags.extend(["--clustering-block", block])
    policy, _ = build_policy(parser().parse_args(flags), MAPPER, defaults=method_defaults(MP3D_V1))
    policy.reset(ObjNavEpisode("test/0", "test", "mp3d", "val", "chair", MP3D_V1.camera(), MP3D_V1.actions(), 500),
                 MAPPER.target_labels("chair"))
    assert policy.settings.frontier_lifecycle.partition == (block or "cognav_cc")
    assert policy.settings.segmentation
    assert isinstance(policy.perception, AscentPerception)
    assert isinstance(policy.closing, AscentClosing)


def test_ascent_ignores_chat_overrides(services, monkeypatch):
    monkeypatch.setattr(llm, 'VerifiedLLMClient', lambda *_: pytest.fail('unexpected chat client'))
    monkeypatch.setenv("LLM_MODEL", "qwen2.5vl:7b")
    monkeypatch.setenv("LLM_NUM_CTX", "4096")
    args = parser().parse_args(["--seed", "0"])
    _, info = build_policy(args, MAPPER, defaults=method_defaults(MP3D_V1))
    assert info['llm']['backend'] == 'blip2'
    assert info['frontier_search']['model'] == pipeline.FRONTIER_MODEL
    assert args.seed == 0


@pytest.mark.parametrize("name,closing", [("ascent", "ascent"), ("ascent-legacy-closing", "legacy")])
def test_record_and_real_reset_agree_on_perception_and_closing(services, name, closing):
    policy, info = build(name)
    policy.reset(ObjNavEpisode("test/0", "test", "mp3d", "val", "chair", MP3D_V1.camera(), MP3D_V1.actions(), 500),
                 MAPPER.target_labels("chair"))
    assert isinstance(policy.perception, AscentPerception)
    assert info["target_closing"]["method"] == closing
    assert info["ascent_perception"]["caption"] == NativeHost.caption
    assert ("ascent_closing" in info) == (closing == "ascent")
    if closing == "ascent":
        assert isinstance(policy.closing, AscentClosing)
        assert not policy.ascent.legacy and policy.native_closing
    else:
        assert type(policy.closing).__name__ == "TargetClosing"
        assert policy.ascent.legacy and not policy.native_closing


def test_ordinary_closed_open_cannot_masquerade_as_ascent(services, monkeypatch):
    for arm in ("ascent", "ascent-legacy-closing"):
        with pytest.raises(ValueError, match="requires the ascent detector"):
            build(arm, "closed_open")
    monkeypatch.setattr(NativeHost, "caption", "chair .")
    with pytest.raises(RuntimeError, match="fixed MP3D caption"):
        build("ascent")


def test_comparison_files_still_select_only_the_original_methods():
    for name, method in (("pigeon", "pigeon"), ("pigeon-legacy-closing", "legacy")):
        assert json.loads((PRESETS / (name + ".json")).read_text()) == {
            "segmentation": True, "target_closing": {"method": method}}


def test_caption_and_filenames_do_not_prove_checkpoint_parity(services, monkeypatch):
    monkeypatch.setattr(NativeHost, "backbone", "Swin-B")
    with pytest.raises(RuntimeError, match="Swin-T OGC"):
        build("ascent")
    monkeypatch.setattr(NativeHost, "backbone", "Swin-T OGC")
    monkeypatch.setattr(Masks, "digest", "other checkpoint")
    with pytest.raises(RuntimeError, match="MobileSAM"):
        build("ascent")


def test_old_native_detector_is_not_the_treatment():
    identity = NativeHost(arguments()).health()
    identity['detector']['metadata']['preprocessing']['picture_retry'] = 'localized'
    with pytest.raises(RuntimeError, match="native model_api"):
        check_ascent_services(identity, 0.4)


@pytest.mark.parametrize('field,value', [('name', 'qwen3-vl'), ('model_type', 'finetuned'),
                                         ('match_head', 'itm'), ('weights', {}), ('wire', {})])
def test_no_verification_substitute(field, value):
    identity = NativeHost(arguments()).health()
    identity['blip2'][field] = value
    with pytest.raises(RuntimeError, match='BLIP-2'):
        check_ascent_services(identity, 0.4)


def test_diagnostic_profile_not_publishable(services, monkeypatch):
    monkeypatch.setattr(NativeHost, 'profile', 'sm120')
    assert build('ascent')[1]['publishable'] is False


def test_separate_sam_endpoint_is_not_native():
    with pytest.raises(ValueError, match='separate segmenter'):
        pipeline.NativePipeline(arguments(segmenter_url='http://localhost:2'))


@pytest.mark.parametrize("name", RELEASES)
@pytest.mark.parametrize("difference", ["format", "bytes", "source", "code"])
def test_native_service_requires_original_artifact_and_provenance(name, difference):
    identity = NativeHost(arguments()).health()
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
