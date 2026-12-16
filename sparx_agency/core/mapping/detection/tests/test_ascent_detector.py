"""The request may restrict output labels, not the GroundingDINO inference caption."""
import numpy as np
import pytest

from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.detection.ascent import AscentDetector
from sparx_agency.core.mapping.detection.ascent_dfine import _LABELS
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


@pytest.mark.parametrize('category,alias', [('counter', 'countertop'), ('chest_of_drawers', 'dresser'),
                                           ('shower', 'shower stall')])
def test_focused_miss_restores_caption_and_maps_alias(monkeypatch, category, alias):
    monkeypatch.setenv('MP3D_FOCUSED_RETRY', '1')
    detector, _, opened = pair()
    target = mp3d_label_mapper().target_labels(category)
    detector.set_prompts(target_stair_prompts(target))

    def detect(rgb):
        opened.calls.append(opened.names)
        if 'stair' in opened.names:
            return []
        assert alias in opened.names
        return [Detection2D(alias, score, (1, 1, 5, 5), 10, 10) for score in (.39, .41)]

    opened.detect = detect
    result, = detector.detect(RGB)
    assert target.accepts(result.label) and result.score == .41
    assert len(opened.calls) == 2 and opened.names == (*LABELS, 'stair')
    assert detector.diagnostics()['goal_filter'][category]['focused_labels'] == [alias]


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


@pytest.mark.parametrize('category,index', [('sofa', 57), ('plant', 58), ('table', 60), ('tv_monitor', 62),
                                           ('sink', 71), ('chair', 56)])
def test_rejected_native_indices_count_once_per_output_prompt(category, index):
    """Match D-FINE canonical names even for the mixed table route. O(aliases)."""
    detector, closed, _ = pair(closed=.799, opened=.399)
    detector.set_prompts(target_stair_prompts(mp3d_label_mapper().target_labels(category)))
    closed.below_gate = {_LABELS[index]: 7, 'unmapped': 4}
    assert detector.detect(RGB) == []
    gate = detector.diagnostics()['goal_filter'][category]
    assert gate['closed_below'] == 7 and gate['accepted'] == 0


def test_picture_sources_track_surviving_boxes_not_frame_alias_count():
    """One weak alias in a frame is not the source of every accepted box. O(proposals)."""
    detector, _, opened = pair()
    opened.decode_log = {}
    proposals = phrase_boxes(['photograph', 'framed photograph', 'photograph'], [.37, .65, .77],
                             [(0, 0, 2, 2), (1, 1, 4, 4), (4, 4, 8, 8)], LABELS, 10, 10, log=opened.decode_log)
    opened.detect = lambda rgb: proposals
    detector.set_prompts(('picture', 'stairs'))
    assert [d.score for d in detector.detect(RGB)] == [.65, .77]
    assert detector.diagnostics()['goal_filter']['picture']['sources'] == ['open', 'photograph_alias']


@pytest.mark.parametrize('category,closed_name,open_name', [('sink', 'sink', 'sink'),
                                                          ('seating', 'bench', 'church pew')])
def test_optional_same_box_agreement_only_on_miss(monkeypatch, category, closed_name, open_name):
    """A weak prediction is not promoted by another object's evidence. O(proposals)."""
    monkeypatch.setenv('MP3D_ASCENT_AGREEMENT', category)
    detector, closed, opened = pair(closed=0.)
    prompts = target_stair_prompts(mp3d_label_mapper().target_labels(category))
    detector.set_prompts(prompts)
    box = (1, 1, 4, 4)
    weak = Detection2D(closed_name, .6, box, 10, 10)
    closed.support = [weak, Detection2D(closed_name, .5, box, 10, 10)]
    stair = Detection2D('stair', .8, (6, 6, 9, 9), 10, 10)
    partner = Detection2D(open_name, .4, box, 10, 10)

    def detect(rgb):
        opened.calls.append(opened.names)
        if 'stair' in opened.names:
            return [stair, partner] if category == 'sink' else [stair]
        return [partner]

    opened.detect = detect
    found = detector.detect(RGB)
    assert [(d.label, d.score) for d in found] == [(category, .6), ('stairs', .8)]
    assert len(opened.calls) == (2 if category == 'seating' else 1)
    assert opened.names == (*LABELS, 'stair')
    gate = detector.diagnostics()['goal_filter'][category]
    assert gate['sources'] == ['agreement'] and gate['agreement']['open_score'] == .4
    partner = Detection2D(open_name, .93, (6, 6, 9, 9), 10, 10)
    assert detector.detect(RGB) == [stair.__class__('stairs', .8, stair.bbox_xyxy, 10, 10)]
    partner = Detection2D(open_name, .6, box, 10, 10)
    closed.detect = lambda rgb: [Detection2D('chair', .9, box, 10, 10)]
    assert [d.label for d in detector.detect(RGB)] == ['stairs']
    closed.support = []
    opened.calls.clear()
    closed.detect = lambda rgb: []
    assert [d.label for d in detector.detect(RGB)] == ['stairs'] and len(opened.calls) == 1


def test_agreement_is_not_a_global_threshold_or_reroute(monkeypatch):
    """Leave ordinary high-confidence COCO boxes and non-study categories untouched. O(1)."""
    monkeypatch.setenv('MP3D_ASCENT_AGREEMENT', 'both')
    detector, closed, opened = pair()
    closed.support = [Detection2D('sink', .79, (2, 2, 8, 8), 10, 10)]
    detector.set_prompts(('sink', 'stairs'))
    assert [d.score for d in detector.detect(RGB)] == [.8]
    assert detector.diagnostics()['goal_filter']['sink']['sources'] == ['closed']
    detector.set_prompts(('potted plant', 'stairs'))
    closed.score = .79
    assert not detector.detect(RGB) and len(opened.calls) == 2
    monkeypatch.setenv('MP3D_ASCENT_AGREEMENT', 'typo')
    with pytest.raises(ValueError, match='AGREEMENT'):
        pair()


def test_photograph_is_a_picture_not_a_substring_rule():
    phrases = ["photograph.", "framed photograph", "framed", "shower photograph", "photograph. seating", "seat", "chair stool"]
    log, cues = {}, []
    detections = phrase_boxes(phrases, [.4] * len(phrases), [(1, 1, 8, 8)] * len(phrases), LABELS, 10, 10,
                              log=log, picture_hints=cues)
    assert [d.label for d in detections] == ["framed photograph"] * 2
    assert log["photograph_alias"] == 1 and sum(log["rejected_labels"].values()) == 5
    assert cues == [(1, 1, 8, 8)]
    detector, _, opened = pair()
    opened.detect = lambda rgb: detections
    detector.set_prompts(("picture", "stairs"))
    assert [d.label for d in detector.detect(RGB)] == ["picture"] * 2


@pytest.mark.parametrize("category,expected", [("picture", ["picture", "stairs"]), ("shower", ["stairs"]),
                                               ("seating", ["stairs"])])
def test_only_picture_retries_a_local_cue_and_never_reroutes_stairs(category, expected):
    detector, _, opened = pair()
    def detect(rgb):
        opened.calls.append(opened.names)
        if opened.names == ("picture",):
            rows = [("picture", .4, (1, 1, 5, 5)), ("picture", .3999, (1, 1, 5, 5)),
                    ("picture", .91, (6, 6, 10, 10)), ("stair", .99, (1, 1, 5, 5))]
        else:
            rows = [("framed photograph", .38, (1, 1, 5, 5)), ("stair", .60, (0, 0, 8, 8)),
                    ("chair", .99, (6, 6, 10, 10)), ("bathtub", .98, (6, 6, 10, 10))]
        return [Detection2D(*row, 10, 10) for row in rows]
    opened.detect = detect
    detector.set_prompts((category, "stairs"))
    assert [d.label for d in detector.detect(RGB)] == expected
    assert opened.calls == [(*LABELS, "stair")] + ([("picture",)] if category == "picture" else [])
    assert opened.names == (*LABELS, "stair")
    if category == "picture":
        retry = detector.diagnostics()["picture_retry"]
        assert retry["below"] == retry["accepted"] == retry["off_cue"] == 1
        assert detector.diagnostics()['goal_filter']['picture']['sources'] == ['picture_retry']


@pytest.mark.parametrize('distractor', ['shower', 'seating'])
def test_target_only_picture_retry_cannot_overrule_competing_object(distractor):
    detector, _, opened = pair(closed=0.)
    box = (1, 1, 9, 9)
    def detect(rgb):
        if opened.names == ('picture',):
            return [Detection2D('picture', .99, box, 10, 10)]
        opened.picture_hints = [box]  # native decoder saw 'framed' here
        return [Detection2D(distractor, .4, box, 10, 10)]
    opened.detect = detect
    detector.set_prompts(('picture', 'stairs'))
    assert detector.detect(RGB) == []
    assert detector.diagnostics()['picture_retry']['competing'] == 1


def test_archived_native_picture_proposal_survives_without_promoting_weak_or_mixed_phrases():
    # Full-caption audit replay, oLBMNvg9in8/000120 step 1 (IoU .890). This tests decoding,
    # not a new inference or a recovered episode. Z6MFQCViBuw/000124's photograph was only .26.
    box = (212.17735, 282.35538, 299.84756, 430.31497)
    opened = phrase_boxes(['photograph', 'photograph', 'couch seating', 'shower curtain'],
                          [.5537244, .26, .95, .95], [box] * 4, LABELS, 640, 480)
    detector, _, branch = pair()
    branch.detect = lambda rgb: opened
    detector.set_prompts(('picture', 'stairs'))
    assert [(d.label, d.bbox_xyxy) for d in detector.detect(RGB)] == [('picture', (212, 282, 300, 430))]
