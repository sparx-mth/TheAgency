"""Detector scope for the frontier experiment; the dataset mapper owns all goal aliases."""

STAIR_LABELS = frozenset(("stairs", "staircase"))


def target_stair_prompts(target):
    """Stable order, including accepted aliases that are not primary detector prompts."""
    return tuple(dict.fromkeys((*target.detector_prompts, *sorted(target.accept_labels), *sorted(STAIR_LABELS))))


def target_mask_floor(settings):
    """The weakest target box the selected closing can consume."""
    closing = settings.target_closing
    if closing.method == "pigeon":
        return closing.pigeon["score_threshold"]
    if closing.method == "ascent":
        from sparx_agency.core.mapping.detection.ascent_vocabulary import OPEN_SCORE
        return OPEN_SCORE
    return min(settings.detection_confidence, closing.track_confidence)
