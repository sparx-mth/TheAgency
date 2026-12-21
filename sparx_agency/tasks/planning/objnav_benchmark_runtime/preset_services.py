"""Service contracts specific to named ObjectNav presets; never change exploration settings."""
from __future__ import annotations

from pathlib import Path

from sparx_agency.core.mapping.detection.ascent_vocabulary import (
    AGREEMENT_IOU, BENCH_QUERY, CAPTION, COCO_SCORE, OPEN_SCORE, agreement_mode)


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
    visual = settings.visual_multifloor
    if visual.enabled and (backend != "ascent" or args.agent != "rpt" or mapper.name != "mp3d"
                           or oracle or getattr(args, "standard_inputs", False)):
        raise ValueError("visual_multifloor requires MP3D visual rpt with ASCENT, not GT or standard inputs")
    if not visual.enabled and any(getattr(args, k, None) is not None
                                  for k in ("rednet_url", "rednet_timeout_s", "rednet_receipt", "rednet_device")):
        raise ValueError("RedNet flags require visual_multifloor")
    if getattr(args, "ascent_priors_dir", None) and visual.priors == "none":
        raise ValueError("statistics are not an input to this treatment")
    pigeon_arm = method == "pigeon" or selected == presets / "pigeon-legacy-closing.json"
    if method in ("ascent", "pigeon") and method != backend:
        raise ValueError(f"{method} closing requires the {method} detector backend")
    if pigeon_arm and backend != "pigeon":
        raise ValueError("pigeon comparison requires the pigeon detector backend")
    if selected == presets / "ascent-legacy-closing.json" and backend != "ascent":
        raise ValueError("ascent comparison requires the ascent detector backend")
    if (backend == "ascent" or pigeon_arm) and (args.agent != "rpt" or oracle or not settings.segmentation
                                              or mapper.name != "mp3d" or method not in (backend, "legacy")):
        raise ValueError(f"{backend} perception requires MP3D visual RPT, MobileSAM and {backend} or legacy closing")
    return pigeon_arm


def visual_services(args, settings, identities):
    """Independent MobileSAM receipt state; pin and exercise RedNet before an episode starts."""
    from sparx_agency.core.mapping.detection.ascent_vocabulary import STAIR_SCORE
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_rednet import HttpRedNet
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_segmenter import HttpSegmenter
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.llm import public_service_url
    from sparx_agency.tasks.mapping.scene_graph.serve.provision_rednet import read_places
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.ascent_priors import load

    _require_mobile_sam(identities)
    prep = identities["detector"]["metadata"]["preprocessing"]
    if prep.get("stair_threshold") != STAIR_SCORE:
        raise RuntimeError("ASCENT service must preserve the original stair threshold")
    visual = settings.visual_multifloor
    scene = read_places(Path(args.rednet_receipt).expanduser().parent) if visual.room_prior else None
    tables, assets = load(getattr(args, "ascent_priors_dir", None), visual)
    sam = HttpSegmenter(public_service_url(args.segmenter_url), timeout_s=args.segmenter_timeout_s,
                        expected_model="mobile_sam.pt")
    if sam.health() != identities["segmenter"]:
        raise RuntimeError("stair and target MobileSAM configurations differ")
    rednet = HttpRedNet(public_service_url(args.rednet_url), args.rednet_receipt, args.rednet_timeout_s,
                        scene=scene, device=args.rednet_device)
    identity = rednet.probe()
    return dict(stair_segmenter=rednet, stair_sam=sam, prior_tables=tables,
                visual_identity=dict(rednet=identity, rednet_url=rednet.url, rednet_timeout_s=rednet.timeout_s,
                                     stair_threshold=STAIR_SCORE, prior_assets=assets, segmenter=identities["segmenter"],
                                     detector=identities["detector"], vlm=identities["VLM"]))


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
    from sparx_agency.core.mapping.detection.ascent import PICTURE_RETRY
    from sparx_agency.core.mapping.detection.ascent_grounding import BOX_GATE, TEXT_GATE
    from sparx_agency.core.mapping.detection.ascent_releases import RELEASES

    meta = identities["detector"]["metadata"]
    cfg = meta["detector_config"]
    prep = meta.get("preprocessing", {})
    open_prep = prep.get("open_vocab", {})
    caption = CAPTION + " stair ."
    if (cfg.get("closed", {}).get("conf_thresh") != COCO_SCORE or cfg.get("open_vocab_backend") != "grounding_dino"
            or cfg.get("open_vocab_config", {}).get("conf_thresh") != OPEN_SCORE
            or prep.get("caption") != caption or open_prep.get("captions") != [caption]):
        raise RuntimeError("ascent needs the fixed MP3D caption and the 0.80/0.40 detector gates")
    components = meta.get("components", {})
    if (open_prep.get("backbone") != "Swin-T OGC" or open_prep.get("box_threshold") != BOX_GATE
            or open_prep.get("text_threshold") != TEXT_GATE):
        raise RuntimeError("ascent requires the Swin-T OGC phrase decoder")
    if prep.get("picture_retry") != PICTURE_RETRY:
        raise RuntimeError("ascent requires the scoped picture retry service; do not reuse an old running detector")
    mode = agreement_mode()
    if prep.get('agreement', 'off') != mode or (mode != 'off' and (
            prep.get('agreement_iou') != AGREEMENT_IOU or prep.get('bench_query') != list(BENCH_QUERY))):
        raise RuntimeError('ascent agreement mode differs from the requested detector contract')
    for name, release in RELEASES.items():
        identity = components.get(name, {})
        if (identity.get("checkpoint_files") != {release.filename: release.sha256}
                or identity.get("checkpoint_sha256") != release.sha256
                or identity.get("checkpoint_source") != release.receipt()):
            raise RuntimeError(f"ascent requires {release.filename} from {release.url}; no converted snapshots")
    _require_mobile_sam(identities)
    if mask_floor > OPEN_SCORE:
        raise RuntimeError("ascent needs MobileSAM masks for all emitted target boxes")
    return OPEN_SCORE  # no weaker box is used; legacy's 0.30 tracking floor is not the emission gate


def configure_ascent(policy, info):
    from sparx_agency.core.mapping.detection.ascent import PICTURE_RETRY
    from sparx_agency.core.planning.object_search.closing.ascent_closing import AscentClosing
    from sparx_agency.core.planning.object_search.closing.ascent_motion import ApproachMotion, PursuitBudget
    from sparx_agency.core.planning.object_search.closing.ascent_observation import AscentPerception
    from sparx_agency.core.planning.object_search.closing.ascent_verifier import MATCH_THRESHOLD
    from sparx_agency.core.planning.object_search.closing.ascent_tracks import AscentTracks

    policy.perception_type = AscentPerception  # selected before episode reset, never inside exploration
    policy.ascent_agreement = agreement_mode()
    info["ascent_perception"] = {"source": "Zeying-Gong/ascent@8f7bbf906c84", "caption": CAPTION + " stair .",
                                "agreement": policy.ascent_agreement,
                                "episode_scope": "post-inference output filter", "mixed_fallback_caption": CAPTION,
                                "closed_threshold": COCO_SCORE, "open_threshold": OPEN_SCORE, "picture_retry": PICTURE_RETRY}
    if policy.settings.target_closing.method == "ascent":
        info["perception_fusion"] = "ASCENT floor-local instance tracks; shared VLM crop and scene check"
        info["segmentation"].update(scope="each emitted target box",
                                    depth="box-intersected eroded mask, measured non-filled pixels, largest DBSCAN cluster")
        info["ascent_closing"] = {"verification": "SAM-emphasized candidate crop + marked scene (not BLIP-2 cosine)",
                                 "surface_support_m": AscentTracks.surface_m,
                                 "stop_on_last_step": True,
                                 "association_m": AscentTracks.association_m, "max_gap_steps": AscentTracks.max_gap,
                                 "cooldown_steps": AscentTracks.cooldown, "no_route_limit": ApproachMotion.no_route_limit,
                                 "block_limit": ApproachMotion.blocked_limit, "in_place_limit": ApproachMotion.in_place_limit,
                                 "match_threshold": MATCH_THRESHOLD, "timeout_steps": AscentClosing.timeout_steps,
                                 "timeout_scope": "emitted pursuit actions until a full cooldown without pursuit",
                                 "stationary_limit": PursuitBudget.stationary_limit,
                                 "relook_displacement_m": PursuitBudget.relook_displacement_m,
                                 "stop_m": AscentClosing.stop_m, "near_m": AscentClosing.near_m,
                                 "stalled_delta_m": AscentClosing.progress_m}


def probe_pigeon(client, llm, settings):
    from sparx_agency.core.planning.object_search.closing.pigeon_settings import PigeonClosingSettings
    from sparx_agency.core.planning.object_search.closing.pigeon_verifier import probe

    stored, llm.answers = llm.answers, None
    try:
        probe(client, PigeonClosingSettings(**settings.target_closing.pigeon))
    finally:
        llm.answers = stored
