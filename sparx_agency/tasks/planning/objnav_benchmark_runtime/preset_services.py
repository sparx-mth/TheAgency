"""Service contracts specific to named ObjectNav presets; never change exploration settings."""
from __future__ import annotations

from pathlib import Path

from sparx_agency.core.mapping.detection.ascent_vocabulary import CAPTION, COCO_SCORE, OPEN_SCORE


def detector_emission_floor(metadata):
    """The weakest target-perception threshold advertised by the selected backend."""
    cfg = metadata["detector_config"]
    if metadata.get("backend") == "closed_open":
        opened = cfg.get("open_vocab_config")
        if isinstance(opened, dict) and opened.get("conf_thresh") is not None:
            return float(opened["conf_thresh"])
    return float(cfg["conf_thresh"])


def _require_mobile_sam(identities):
    masks = identities.get("segmenter", {})
    if (masks.get("model") != "mobile_sam.pt" or masks.get("metadata", {}).get("checkpoint_sha256") !=
            "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"):
        raise RuntimeError("paper perception requires the pinned MobileSAM checkpoint")


def check_selection(settings, args, mapper, oracle):
    backend = getattr(args, "detector_backend", None)
    method = settings.target_closing.method
    presets = Path(__file__).resolve().with_name("presets")
    selected = Path(args.policy_config).resolve() if args.policy_config else None
    pigeon_arm = method == "pigeon" or selected == presets / "pigeon-legacy-closing.json"
    if method in ("ascent", "pigeon") and method != backend:
        raise ValueError(f"{method} closing requires the {method} detector backend")
    if pigeon_arm and backend != "pigeon":
        raise ValueError("pigeon comparison requires the pigeon detector backend")
    if selected == presets / "ascent-legacy-closing.json" and backend != "ascent":
        raise ValueError("ascent comparison requires the ascent detector backend")
    if pigeon_arm and oracle:
        raise ValueError("pigeon perception has no ground-truth arm; only the ascent actor takes simulator boxes")
    if (backend == "ascent" or pigeon_arm) and (args.agent != "rpt" or not settings.segmentation
                                              or mapper.name != "mp3d" or method not in (backend, "legacy")):
        raise ValueError(f"{backend} perception requires MP3D visual RPT, MobileSAM and {backend} or legacy closing")
    return pigeon_arm


def check_pigeon_services(identities, detector, settings):
    from sparx_agency.tasks.mapping.scene_graph.serve.provision_pigeon import YOLOV7_E6E, YOLOV7_COMMIT

    meta = identities["detector"]["metadata"]
    cfg = meta["detector_config"]
    yolo, owl = cfg.get("yolov7", {}), cfg.get("owlv2", {})
    if (cfg.get("target_gate") != 0.30 or cfg.get("stairs_gate") != 0.15 or cfg.get("multi_floor") is not True
            or yolo.get("conf_thresh") != 0.25 or yolo.get("iou_thresh") != 0.45 or yolo.get("imgsz") != 640
            or owl.get("conf_thresh") != 0.20 or (owl.get("input_width"), owl.get("input_height")) != (640, 480)):
        raise RuntimeError("pigeon requires the MP3D YOLOv7/OWLv2 configuration and target/stair gates")
    components = meta.get("components", {})
    if (components.get("yolov7", {}).get("checkpoint_sha256") != YOLOV7_E6E["sha256"] or
            components.get("yolov7_source", {}).get("checkpoint_source", {}).get("commit") != YOLOV7_COMMIT or
            components.get("owlv2", {}).get("checkpoint_files", {}).get("model.safetensors") !=
            "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7"):
        raise RuntimeError("pigeon requires the pinned YOLOv7-E6E, loader and OWLv2 ensemble weights")
    _require_mobile_sam(identities)
    if settings.method == "pigeon":
        if settings.pigeon["score_threshold"] < cfg["target_gate"]:
            raise ValueError("pigeon score_threshold is below the detector target gate")
        if settings.pigeon["final_check"]["enabled"] and not detector.recheck_available:
            raise RuntimeError("pigeon final checking requires /detect/recheck")


def configure_pigeon(policy, info):
    from sparx_agency.core.planning.object_search.closing.pigeon_settings import paper_class_name
    from sparx_agency.core.planning.object_search.perception.cycle import PerBoxTargetStairCycle
    from sparx_agency.core.planning.object_search.perception.target_prompts import STAIR_LABELS

    method = policy.settings.target_closing
    policy.perception_type = PerBoxTargetStairCycle
    if method.pigeon.get("paper_class_names", True):
        stairs = tuple(sorted(STAIR_LABELS)) if policy.settings.multifloor.enabled else ()
        policy.episode_prompts = lambda target: (paper_class_name(target.category), *stairs)
        info["detector_scope"] = "one PIGEON category + enabled stair context"
    if method.method == "pigeon":
        info["perception_fusion"] = "PIGEON masked voxel tracks; shared VLM verification"
        info["segmentation"].update(scope="each target box at the PIGEON score threshold", depth="eroded mask cloud")


def check_ascent_services(identities, mask_floor):
    from sparx_agency.core.mapping.detection.ascent_grounding import BOX_GATE, TEXT_GATE
    from sparx_agency.core.mapping.detection.ascent_releases import RELEASES
    from sparx_agency.core.mapping.detection.ascent_vocabulary import COCO, GOALS, LABELS, STAIR_SCORE
    from sparx_agency.tasks.mapping.scene_graph.serve.native_mobile_sam import MOBILE_REV
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.reference import (
        BLIP_WEIGHTS, MODEL_WEIGHTS, WIRE)

    meta = identities["detector"]["metadata"]
    cfg = meta["detector_config"]
    prep = meta.get("preprocessing", {})
    open_prep = prep.get("open_vocab", {})
    caption = CAPTION + " stair ."
    if (meta.get('backend') != 'ascent' or cfg.get('conf_thresh') != OPEN_SCORE
            or cfg.get("closed", {}).get("conf_thresh") != COCO_SCORE or cfg.get("open_vocab_backend") != "grounding_dino"
            or cfg.get("open_vocab_config", {}).get("conf_thresh") != OPEN_SCORE
            or prep.get("caption") != caption or open_prep.get("captions") != [caption]
            or prep.get('closed_prompts') != list(COCO) or prep.get('open_prompts') != [*LABELS, 'stair']):
        raise RuntimeError("ascent needs the fixed MP3D caption and the 0.80/0.40 detector gates")
    components = meta.get("components", {})
    if (open_prep.get("backbone") != "Swin-T OGC" or open_prep.get("box_threshold") != BOX_GATE
            or open_prep.get("text_threshold") != TEXT_GATE):
        raise RuntimeError("ascent requires the Swin-T OGC phrase decoder")
    if (meta.get('wire') != WIRE or prep.get('picture_retry') or prep.get('goal_names') != GOALS
            or prep.get('stair_threshold') != STAIR_SCORE or prep.get('mixed_fallback_caption') != CAPTION
            or prep.get('closed') != {'resolution': [640, 640], 'server_gate_exclusive': 0.4}
            or open_prep.get('resize') is not False or not open_prep.get('operator_sha256')):
        raise RuntimeError('ASCENT requires the native model_api JPEG and routing contract, not /detect/scoped')
    for name, release in RELEASES.items():
        identity = components.get(name, {})
        if (identity.get("checkpoint_files") != {release.filename: release.sha256}
                or identity.get("checkpoint_sha256") != release.sha256
                or identity.get("checkpoint_source") != release.receipt()):
            raise RuntimeError(f"ascent requires {release.filename} from {release.url}; no converted snapshots")
    _require_mobile_sam(identities)
    mask = identities['segmenter']['metadata']
    if (mask.get('mobile_sam_revision') != MOBILE_REV or mask.get('model_type') != 'vit_t'
            or mask.get('multimask_output') is not False or mask.get('wire') != WIRE):
        raise RuntimeError('ASCENT requires pinned single-prompt MobileSAM')
    blip = identities.get('blip2', {})
    if (blip.get('name') != 'blip2_image_text_matching' or blip.get('model_type') != 'pretrain'
            or blip.get('match_head') != 'itc' or blip.get('weights') != BLIP_WEIGHTS or blip.get('wire') != WIRE):
        raise RuntimeError('ASCENT requires native BLIP-2 pretrain ITC')
    if identities.get('ram', {}).get('weights') != MODEL_WEIGHTS['ram_plus_swin_large_14m.pth']:
        raise RuntimeError('ASCENT requires native RAM++')
    if any(identities[name].get('device') != 'cuda:0' for name in ('detector', 'segmenter', 'blip2')):
        raise RuntimeError('ASCENT requires CUDA target inference')
    if mask_floor > OPEN_SCORE:
        raise RuntimeError("ascent needs MobileSAM masks for all emitted target boxes")
    return OPEN_SCORE  # no weaker box is used; legacy's 0.30 tracking floor is not the emission gate


def configure_ascent(policy, info):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.reference import TARGET_PROMPT

    pipeline = policy.ascent
    info['ascent_runtime'] = pipeline.receipt
    if pipeline.ground_truth is not None:
        info['ascent_ground_truth'] = pipeline.ground_truth.describe()
    info['ascent_perception'] = dict(caption=CAPTION + ' stair .', mixed_fallback_caption=CAPTION,
                                     closed_threshold=COCO_SCORE, open_threshold=OPEN_SCORE,
                                     episode_scope='VLFM task ID after full-caption inference')
    if pipeline.receipt['packages']['profile'] != 'release':
        info['publishable'] = False
    if policy.native_closing:
        info['ascent_closing'] = dict(implementation='Ascent_Policy.act', verification='BLIP-2 pretrain ITC',
                                      prompt=TARGET_PROMPT, score_lag=1, input='whole unmarked RGB',
                                      exploration_motion='RPT including non-target camera and stair movement',
                                      controller='WrappedPointNavResNetPolicy', handoff='_explore',
                                      match_threshold=0.15, timeout_steps=100, stop_m=0.6, near_m=1.0,
                                      stalled_delta_m=0.1)


def probe_pigeon(client, llm, settings):
    from sparx_agency.core.planning.object_search.closing.pigeon_settings import PigeonClosingSettings
    from sparx_agency.core.planning.object_search.closing.pigeon_verifier import probe

    stored, llm.answers = llm.answers, None
    try:
        probe(client, PigeonClosingSettings(**settings.target_closing.pigeon))
    finally:
        llm.answers = stored
