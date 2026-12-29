"""The request may restrict output labels, not the GroundingDINO inference caption."""
import numpy as np
import pytest

from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.detection.ascent import AscentDetector
from sparx_agency.core.mapping.detection.ascent_dfine import proposals
from sparx_agency.core.mapping.detection.ascent_grounding import BOX_GATE, TEXT_GATE, phrase_boxes
from sparx_agency.core.mapping.detection.ascent_vocabulary import CAPTION, COCO, GOALS, LABELS
from sparx_agency.core.mapping.detection.closed_open import ClosedOpenConfig
from sparx_agency.core.mapping.detection.dfine import DFineConfig
from sparx_agency.core.mapping.detection.grounding_dino import GroundingDinoConfig
from sparx_agency.core.mapping.interfaces.detection_model import DetectionModel
from sparx_agency.core.planning.object_search.perception.target_prompts import target_stair_prompts
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import CATEGORIES, mp3d_label_mapper


class Branch(DetectionModel):
    def __init__(self, score):
        self.score = score
        self.calls = []

    def set_prompts(self, prompts):
        self.names = tuple(prompts)

    def detect(self, rgb):
        self.calls.append(self.names)
        return [Detection2D(n, self.score, (2, 2, 8, 8), 10, 10) for n in self.names]


def pair(closed=0.8, opened=0.4):
    cfg = ClosedOpenConfig(DFineConfig(conf_thresh=0.8), "grounding_dino", GroundingDinoConfig(conf_thresh=0.4))
    a, b = Branch(closed), Branch(opened)
    return AscentDetector(cfg, closed_detector=a, open_detector=b), a, b


RGB = np.zeros((10, 10, 3), np.uint8)


def test_native_phrase_scores_and_query_order_not_category_mean_top_k():
    assert (BOX_GATE, TEXT_GATE) == (0.35, 0.25)
    boxes = [[-1., 2.51, 8., 11.]] * 4
    found = phrase_boxes(["coffee table", "chair. table", "framed photograph", "stair"],
                         [.41, .99, .45, .90], boxes, (*LABELS, "stair"), 10, 10)
    assert [(d.label, d.score) for d in found] == [("coffee table", .41), ("framed photograph", .45), ("stair", .90)]
    assert all(d.bbox_xyxy == (-1., 2.51, 8., 11.) for d in found)


def test_dfine_server_floor_is_strict_and_round_trips_normalized_float32_boxes():
    labels = np.array([[56, 56, 56, 60]])
    scores = np.array([[.40, .78174, .80, .89]], np.float32)
    boxes = np.array([[[-1.8, 2.3, 400.5, 481.1]] * 4], np.float32)
    result = proposals(labels, boxes, scores, 640, 480)
    assert [d.label for d in result] == ['chair', 'chair', 'dining table']
    assert [d.score for d in result] == scores[0, 1:].tolist()
    scale = np.array([640, 480, 640, 480])
    expected = (boxes[0, 0] / scale.astype(np.float32)) * scale
    assert result[0].bbox_xyxy == tuple(expected)


@pytest.mark.parametrize("category", CATEGORIES)
def test_full_inference_and_only_goal_results_in_the_real_mp3d_allowlist(category):
    assert tuple(GOALS) == CATEGORIES
    assert CAPTION == ("chair . table . dining table . coffee table . side table . desk . framed photograph . "
                       "cabinet . pillow . couch . bed . nightstand . potted plant . sink . toilet . stool . towel . "
                       "tv . shower . bathtub . counter . fireplace . gym equipment . seating . clothes .")
    target = mp3d_label_mapper().target_labels(category)
    detector, closed, opened = pair()
    detector.set_prompts(target_stair_prompts(target))
    found = detector.detect(RGB)
    assert closed.calls == [COCO]
    assert opened.calls == [(*LABELS, "stair")]
    assert len(found) == 1 and target.accepts(found[0].label)
    assert found[0].score == (0.8 if set(GOALS[category].split("|")) & set(COCO) else 0.4)


def test_closed_miss_is_not_replaced_by_an_open_box_except_for_mixed_table():
    detector, _, opened = pair(closed=0.7999, opened=0.60)
    detector.set_prompts(("chair", "stairs"))
    assert [d.label for d in detector.detect(RGB)] == ["stairs"]
    detector.set_prompts(("table", "desk"))
    assert {d.label for d in detector.detect(RGB)} == {"table", "desk"}
    assert opened.calls[-1] == LABELS and opened.names == (*LABELS, "stair")
    opened.score = 0.3999
    detector.set_prompts(("towel",))
    assert detector.detect(RGB) == []


def test_only_exact_pinned_picture_phrase_is_a_goal():
    phrases = ["photograph.", "framed photograph", "framed", "shower photograph", "photograph. seating", "seat", "chair stool"]
    log = {}
    detections = phrase_boxes(phrases, [.4] * len(phrases), [(1, 1, 8, 8)] * len(phrases), LABELS, 10, 10,
                              log=log)
    assert [d.label for d in detections] == ["framed photograph"]
    assert sum(log["rejected_labels"].values()) == 6
    detector, _, opened = pair()
    opened.detect = lambda rgb: detections
    detector.set_prompts(("picture", "stairs"))
    assert [d.label for d in detector.detect(RGB)] == ["picture"]


@pytest.mark.parametrize("category", ["picture", "shower", "seating"])
def test_weak_cue_does_not_trigger_an_extra_query(category):
    detector, _, opened = pair()
    def detect(rgb):
        opened.calls.append(opened.names)
        rows = [("framed photograph", .38, (1, 1, 5, 5)), ("stair", .60, (0, 0, 8, 8)),
                ("chair", .99, (6, 6, 10, 10)), ("bathtub", .98, (6, 6, 10, 10))]
        return [Detection2D(*row, 10, 10) for row in rows]
    opened.detect = detect
    detector.set_prompts((category, "stairs"))
    assert [d.label for d in detector.detect(RGB)] == ['stairs']
    assert opened.calls == [(*LABELS, "stair")]
    assert opened.names == (*LABELS, "stair")


@pytest.mark.parametrize('category,expected', [('chair', .8), ('stool', .99), ('seating', .99)])
def test_overlapping_open_stool_is_not_a_veto_or_a_chair_alias(category, expected):
    detector, _, _ = pair(closed=.8, opened=.99)
    detector.set_prompts((category,))
    assert [(d.label, d.score) for d in detector.detect(RGB)] == [(category, expected)]


def test_archived_native_picture_proposal_requires_the_full_phrase_even_at_high_confidence():
    # Full-caption audit replay, oLBMNvg9in8/000120 step 1 (IoU .890). This tests decoding,
    # not a new inference or a recovered episode. Z6MFQCViBuw/000124's photograph was only .26.
    box = (212.17735, 282.35538, 299.84756, 430.31497)
    opened = phrase_boxes(['photograph', 'photograph', 'couch seating', 'shower curtain'],
                          [.5537244, .26, .95, .95], [box] * 4, LABELS, 640, 480)
    detector, _, branch = pair()
    branch.detect = lambda rgb: opened
    detector.set_prompts(('picture', 'stairs'))
    assert detector.detect(RGB) == []
