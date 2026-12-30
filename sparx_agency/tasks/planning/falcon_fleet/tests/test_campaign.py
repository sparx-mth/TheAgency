import json

from sparx_agency.tasks.planning.falcon_fleet.campaign import summarize


def run(tmp_path, stamp, arm, pair, repeat, known, travel, sent=0):
    d = tmp_path / ("%s_sharing-%s" % (stamp, arm))
    d.mkdir()
    (d / "trial.txt").write_text("%s %d\n" % (pair, repeat))
    (d / "summary.json").write_text(json.dumps({
        "fleet_known_m2": known, "fleet_travel_m": travel, "radio": {"sent_bytes": {"d1": sent}}}))


def test_arms_and_pairs_are_compared_only_where_both_arms_ran(tmp_path):
    run(tmp_path, "01", "on", "A", 1, 600.0, 100.0, sent=5000)
    run(tmp_path, "02", "off", "A", 1, 500.0, 80.0)
    run(tmp_path, "03", "off", "B", 1, 400.0, 50.0)
    run(tmp_path, "04", "on", "B", 1, 300.0, 60.0)
    run(tmp_path, "05", "on", "C", 1, 999.0, 10.0)          # its off run never finished
    (tmp_path / "06_sharing-off").mkdir()                   # killed before summarizing
    summary = summarize(str(tmp_path))
    assert summary["arms"]["on"]["fleet_known_m2"]["n"] == 3
    assert summary["arms"]["off"]["fleet_known_m2"]["mean"] == 450.0
    paired = summary["paired_on_minus_off"]["fleet_known_m2"]
    assert paired["n"] == 2 and paired["mean"] == 0.0 and paired["on_better"] == 1
    assert summary["arms"]["on"]["bytes"]["max"] == 5000


def test_a_run_killed_while_writing_its_summary_is_skipped(tmp_path):
    run(tmp_path, "01", "on", "A", 1, 600.0, 100.0)
    killed = tmp_path / "02_sharing-off"
    killed.mkdir()
    (killed / "trial.txt").write_text("A 1\n")
    (killed / "summary.json").write_text("")
    summary = summarize(str(tmp_path))
    assert [r["arm"] for r in summary["runs"]] == ["on"]


def test_a_run_without_coverage_does_not_break_the_ratio(tmp_path):
    run(tmp_path, "01", "on", "A", 1, None, 100.0)
    run(tmp_path, "02", "off", "A", 1, 500.0, 80.0)
    summary = summarize(str(tmp_path))
    assert summary["runs"][0]["m2_per_m"] is None
    assert summary["paired_on_minus_off"]["m2_per_m"]["n"] == 0
