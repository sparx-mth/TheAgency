"""Service contracts specific to named ObjectNav presets; never change exploration settings."""
from __future__ import annotations

from sparx_agency.core.mapping.detection.ascent_vocabulary import CAPTION, COCO_SCORE, OPEN_SCORE


def answer_validator(settings):
    from sparx_agency.core.planning.object_search.frontier_views.scoring import frontier_probability

    if settings.target_closing.method != "pigeon":
        return frontier_probability  # ASCENT uses this same numeric wire schema
    from sparx_agency.core.planning.object_search.closing.pigeon_prompts import is_verifier_reply

    def validate(reply):
        if not is_verifier_reply(reply):
            frontier_probability(reply)
    return validate


def check_selection(settings, args, mapper, oracle):
    backend = getattr(args, "detector_backend", None)
    if settings.target_closing.method == "ascent" and backend != "ascent":
        raise ValueError("ascent closing requires the ascent detector backend")
    if backend == "ascent" and (args.agent != "rpt" or oracle or not settings.segmentation or mapper.name != "mp3d"
                               or settings.target_closing.method not in ("ascent", "legacy")):
        raise ValueError("ascent perception requires MP3D visual RPT, MobileSAM and ascent or legacy closing")


def check_ascent_services(identities, mask_floor):
    meta = identities["detector"]["metadata"]
    cfg = meta["detector_config"]
    prep = meta.get("preprocessing", {})
    caption = CAPTION + " stair ."
    if (cfg.get("closed", {}).get("conf_thresh") != COCO_SCORE or cfg.get("open_vocab_backend") != "grounding_dino"
            or cfg.get("open_vocab_config", {}).get("conf_thresh") != OPEN_SCORE
            or prep.get("caption") != caption or prep.get("open_vocab", {}).get("captions") != [caption]):
        raise RuntimeError("ascent needs the fixed MP3D caption and the 0.80/0.40 detector gates")
    if identities.get("segmenter", {}).get("model") != "mobile_sam.pt" or mask_floor > OPEN_SCORE:
        raise RuntimeError("ascent needs MobileSAM masks for all emitted target boxes")
    return OPEN_SCORE  # no weaker box is used; legacy's 0.30 tracking floor is not the emission gate


def configure_ascent(policy, info):
    from sparx_agency.core.planning.object_search.closing.ascent_closing import AscentClosing
    from sparx_agency.core.planning.object_search.closing.ascent_observation import AscentPerception
    from sparx_agency.core.planning.object_search.closing.ascent_verifier import MATCH_THRESHOLD

    policy.perception_type = AscentPerception  # selected before episode reset, never inside exploration
    info["ascent_perception"] = {"source": "Zeying-Gong/ascent@8f7bbf906c84", "caption": CAPTION + " stair .",
                                "episode_scope": "post-inference output filter", "mixed_fallback_caption": CAPTION,
                                "closed_threshold": COCO_SCORE, "open_threshold": OPEN_SCORE}
    if policy.settings.target_closing.method == "ascent":
        info["segmentation"].update(scope="each emitted target box", depth="eroded mask to largest 3D DBSCAN cluster")
        info["ascent_closing"] = {"verification": "shared VLM image-text score (not BLIP-2 cosine)",
                                 "match_threshold": MATCH_THRESHOLD, "timeout_steps": AscentClosing.timeout_steps,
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
