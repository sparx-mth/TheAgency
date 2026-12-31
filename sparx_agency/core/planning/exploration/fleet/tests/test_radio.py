import pytest

from sparx_agency.core.planning.exploration.fleet.radio import Radio, RadioSettings


def test_everyone_but_the_sender_hears_after_the_latency():
    radio = Radio(["d1", "d2", "d3"], RadioSettings(latency_s=0.1))
    assert radio.send("d1", "hello", "Status", now_s=0.0)
    assert radio.deliver(0.05) == []
    assert sorted(radio.deliver(0.1)) == [("d2", "hello"), ("d3", "hello")]
    assert radio.deliver(1.0) == []


def test_over_budget_messages_are_dropped_then_the_bucket_refills():
    radio = Radio(["d1", "d2"], RadioSettings(bytes_per_s=100, burst_bytes=100, latency_s=0))
    assert radio.send("d1", "x" * 80, "GridPatch", now_s=0.0)
    assert not radio.send("d1", "x" * 80, "GridPatch", now_s=0.1)
    assert radio.stats["d1"].throttled_messages == 1
    assert radio.send("d1", "x" * 80, "GridPatch", now_s=1.0)
    assert radio.stats["d1"].sent_bytes == 160
    assert radio.stats["d1"].by_type["GridPatch"] == 160


def test_loss_is_seeded_and_counted():
    def run():
        radio = Radio(["d1", "d2"], RadioSettings(loss_probability=0.5, latency_s=0, seed=7))
        for t in range(100):
            radio.send("d1", "m", "PoseReport", now_s=float(t))
        return radio.stats["d1"].lost_deliveries, len(radio.deliver(1000.0))
    first, second = run(), run()
    assert first == second
    lost, delivered = first
    assert lost + delivered == 100 and 20 < lost < 80


def test_deliveries_keep_send_order_for_equal_times():
    radio = Radio(["d1", "d2"], RadioSettings(latency_s=0))
    for text in ("a", "b", "c"):
        radio.send("d1", text, "Status", now_s=0.0)
    assert [payload for _, payload in radio.deliver(0.0)] == ["a", "b", "c"]


def test_unknown_sender_and_bad_settings_are_refused():
    with pytest.raises(KeyError):
        Radio(["d1"]).send("d9", "m", "Status", 0.0)
    with pytest.raises(ValueError):
        Radio(["d1", "d1"])
    with pytest.raises(ValueError):
        RadioSettings(loss_probability=1.0)


def test_withheld_types_never_go_on_the_air_or_count_as_sent():
    radio = Radio(["d1", "d2"], RadioSettings(latency_s=0, withheld_types=("GridPatch",)))
    assert not radio.send("d1", "map", "GridPatch", now_s=0.0)
    assert radio.send("d1", "pose", "PoseReport", now_s=0.0)
    assert radio.deliver(0.0) == [("d2", "pose")]
    stats = radio.stats["d1"]
    assert (stats.withheld_messages, stats.sent_messages, stats.by_type["GridPatch"]) == (1, 1, 0)


def test_a_misspelt_withheld_type_is_refused():
    with pytest.raises(ValueError, match="GridPatches"):
        RadioSettings(withheld_types=("GridPatches",))


def test_the_record_says_what_each_message_carried_where_it_went_and_who_got_it():
    events = []
    radio = Radio(["d1", "d2", "d3"], RadioSettings(bytes_per_s=10, burst_bytes=10, latency_s=0.1,
                                                     withheld_types=("Intent",)),
                  record=lambda **event: events.append(event))
    radio.send("d1", "hello", "Status", now_s=0.0)
    radio.send("d1", "too long for it", "GridPatch", now_s=0.0)
    radio.send("d2", "plan", "Intent", now_s=0.0)
    radio.deliver(0.1)
    sends = [(e["id"], e["kind"], e["fate"], e["bytes"], e["payload"]) for e in events if e["event"] == "send"]
    assert sends == [(1, "Status", "sent", 5, "hello"), (2, "GridPatch", "throttled", 15, "too long for it"),
                     (3, "Intent", "withheld", 4, "plan")]
    assert sorted((e["id"], e["receiver"]) for e in events if e["event"] == "deliver") == [(1, "d2"), (1, "d3")]


def test_a_lost_delivery_is_named_in_the_record():
    events = []
    radio = Radio(["d1", "d2"], RadioSettings(loss_probability=0.999, latency_s=0), record=lambda **e: events.append(e))
    radio.send("d1", "m", "PoseReport", now_s=0.0)
    assert events[0]["fate"] == "sent" and events[0]["lost_to"] == ["d2"]
    assert radio.deliver(1.0) == []
