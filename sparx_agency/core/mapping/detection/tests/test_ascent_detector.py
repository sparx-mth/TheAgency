"""The request may restrict output labels, not the GroundingDINO inference caption."""
import numpy as np
import pytest

from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.detection.ascent import AscentDetector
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
    boxes = [[-1., 2., 8., 11.]] * 4
    found = phrase_boxes(["coffee table", "chair. table", "framed photograph.", "stair"],
                         [.41, .99, .45, .90], boxes, (*LABELS, "stair"), 10, 10)
    assert [(d.label, d.score) for d in found] == [("coffee table", .41), ("framed photograph", .45), ("stair", .90)]
    assert all(d.bbox_xyxy == (0, 2, 8, 10) for d in found)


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
