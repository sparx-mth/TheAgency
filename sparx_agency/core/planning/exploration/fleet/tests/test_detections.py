import pytest

from sparx_agency.core.planning.exploration.fleet import Detection, DetectionBoard


def seen(drone, label, x, confidence, y=0.0):
    return Detection(drone, 0.0, label, x, y, 1.0, confidence)


def test_two_drones_seeing_one_object_fuse_into_one():
    board = DetectionBoard(merge_radius_m=1.0)
    board.add(seen("R1", "barrel", 2.0, 0.6))
    fused = board.add(seen("R2", "barrel", 2.4, 0.9))
    assert len(board.objects) == 1
    assert fused.seen_by == {"R1", "R2"} and fused.sightings == 2
    assert fused.confidence == 0.9
    assert fused.x == pytest.approx((2.0 * 0.6 + 2.4 * 0.9) / 1.5)


def test_different_labels_or_far_apart_stay_separate():
    board = DetectionBoard(merge_radius_m=1.0)
    board.add(seen("R1", "barrel", 0.0, 0.8))
    board.add(seen("R2", "chair", 0.1, 0.8))
    board.add(seen("R2", "barrel", 5.0, 0.8))
    assert len(board.objects) == 3


def test_found_filters_by_label_and_confidence():
    board = DetectionBoard()
    board.add(seen("R1", "barrel", 0.0, 0.4))
    board.add(seen("R1", "barrel", 9.0, 0.8))
    assert [o.x for o in board.found("barrel", 0.5)] == [9.0]
    assert board.found("chair", 0.0) == []


def test_zero_confidence_sightings_do_not_divide_by_zero():
    board = DetectionBoard()
    board.add(seen("R1", "barrel", 1.0, 0.0))
    fused = board.add(seen("R2", "barrel", 1.2, 0.0))
    assert fused.x == 1.0 and fused.sightings == 2


def test_out_of_range_confidence_is_refused():
    with pytest.raises(ValueError, match="confidence"):
        seen("R1", "barrel", 0.0, 1.5)
