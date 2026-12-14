from sparx_agency.tasks.planning.falcon_fleet.metrics import MetricsLog, read, summarize, time_to_fraction


def write_drone(run_dir, drone, rows):
    log = MetricsLog(str(run_dir / ("drone_%s.jsonl" % drone)))
    for t, travel, own, merged, mode in rows:
        log.write(t=t, drone=drone, travel_m=travel, own_known_m2=own, merged_known_m2=merged, mode=mode)
    log.close()


def test_time_to_fraction_counts_from_the_first_sample():
    samples = [{"t": 10.0, "k": 0}, {"t": 15.0, "k": 50}, {"t": 20.0, "k": 90}, {"t": 30.0, "k": 100}]
    assert time_to_fraction(samples, "k", 0.8) == 10.0
    assert time_to_fraction([], "k", 0.8) is None


def test_summary_adds_fleet_travel_and_keeps_the_last_radio_line(tmp_path):
    write_drone(tmp_path, "d1", [(0, 0.0, 1, 1, "looking_around"), (60, 12.0, 80, 120, "exhausted")])
    write_drone(tmp_path, "d2", [(0, 0.0, 1, 1, "looking_around"), (60, 10.5, 70, 118, "waiting")])
    radio = MetricsLog(str(tmp_path / "radio.jsonl"))
    radio.write(t=30, sent_bytes={"d1": 100})
    radio.write(t=60, sent_bytes={"d1": 900})
    radio.close()
    summary = summarize(str(tmp_path))
    assert summary["fleet_travel_m"] == 22.5
    assert summary["fleet_known_m2"] == 120
    assert summary["drones"]["d2"]["final_mode"] == "waiting"
    assert summary["radio"]["sent_bytes"] == {"d1": 900}
    assert read(str(tmp_path / "drone_d1.jsonl"))[0]["mode"] == "looking_around"
