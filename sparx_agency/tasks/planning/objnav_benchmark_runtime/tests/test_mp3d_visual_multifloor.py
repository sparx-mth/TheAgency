"""MP3D multi-floor treatment selection and isolated data adapter tests."""
import pytest

from sparx_agency.core.planning.object_search.multifloor.settings import VisualMultiFloorSettings
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.ascent_priors import (
    convert_sheet, floor_rows, load, room_rows)


def test_no_prior_reads_and_category_train_only(tmp_path):
    assert load(None, VisualMultiFloorSettings(mode="active")) == ({}, {})
    columns = ("category", "train_floor2_1", "train_floor2_2", "train_floor3_1", "train_floor3_2",
               "train_floor3_3", "val_floor2_1")
    bed = ("bed", 40, 60, 0, 0, 0, 999)
    rows = floor_rows(iter([columns, bed, ("tv_monitor", 25, 75, 25, 70, 5, 15)]))
    assert rows["bed"] == {2: [.4, .6]} and rows["tv"][3] == [.25, .7, .05]
    for bad in (bed, ("sofa", 20, -1, 1, 1, 0, 0), ("sofa", 1, float("inf"), 1, 1, 1, 0)):
        with pytest.raises(ValueError):
            floor_rows(iter([columns, bed, bad]))
    with pytest.raises(ValueError):
        convert_sheet(tmp_path / "hm3d_floor_object_possibility.xlsx")


def test_directed_room_weights():
    links = [dict(source="couch", target="office", weight=.25), dict(source="couch", target="hall", weight=.75)]
    row = room_rows(dict(directed=True, links=links))["couch"]
    assert row["office"] == .25 and row["bedroom"] == 0 and len(row) == 10
    for invalid in (dict(directed=False, links=links), dict(directed=True, links=links * 2),
                    dict(directed=True, links=[dict(links[0], weight=1.1)])):
        with pytest.raises(ValueError):
            room_rows(invalid)
