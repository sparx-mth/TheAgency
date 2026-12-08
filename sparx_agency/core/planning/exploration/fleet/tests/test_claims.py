import pytest

from sparx_agency.core.planning.exploration.fleet import ClaimBoard, ClaimSettings, FailedViewpoint, Intent


def board(own="R1"):
    return ClaimBoard(own, ClaimSettings(claim_radius_m=1.0, intent_ttl_s=10.0, failure_ttl_s=30.0))


def test_only_live_peer_intents_are_claimed():
    claims = board()
    claims.record_intent(Intent("R1", 0.0, 9.0, 9.0, 0.0))
    claims.record_intent(Intent("R2", 0.0, 1.0, 2.0, 0.0))
    assert claims.claimed(now_s=5.0) == [((1.0, 2.0), 1.0)]
    assert claims.claimed(now_s=11.0) == []


def test_newer_intent_replaces_older_and_late_arrivals_are_ignored():
    claims = board()
    claims.record_intent(Intent("R2", 5.0, 3.0, 3.0, 0.0))
    claims.record_intent(Intent("R2", 2.0, 0.0, 0.0, 0.0))
    assert claims.claimed(now_s=6.0) == [((3.0, 3.0), 1.0)]


def test_peer_failures_are_shared_and_expire():
    claims = board()
    claims.record_failure(FailedViewpoint("R2", 0.0, 4.0, 4.0, 1.5))
    claims.record_failure(FailedViewpoint("R1", 0.0, 5.0, 5.0, 0.0))
    assert claims.peer_rejected(now_s=10.0) == [((4.0, 4.0), 1.5)]
    assert claims.peer_rejected(now_s=31.0) == []


def test_later_claimant_yields_and_ties_go_to_smaller_id():
    r1, r2 = board("R1"), board("R2")
    first = Intent("R1", 1.0, 2.0, 2.0, 0.0)
    second = Intent("R2", 2.0, 2.5, 2.0, 0.0)
    r1.record_intent(second)
    r2.record_intent(first)
    assert not r1.must_yield(first, now_s=3.0)
    assert r2.must_yield(second, now_s=3.0)

    tie_r2 = Intent("R2", 1.0, 2.0, 2.0, 0.0)
    r1.record_intent(tie_r2)
    r2.record_intent(first)
    assert not r1.must_yield(first, now_s=3.0)
    assert r2.must_yield(tie_r2, now_s=3.0)


def test_distant_claims_never_force_a_yield():
    claims = board("R2")
    claims.record_intent(Intent("R1", 0.0, 0.0, 0.0, 0.0))
    assert not claims.must_yield(Intent("R2", 5.0, 3.0, 0.0, 0.0), now_s=5.0)


def test_invalid_settings_are_refused():
    with pytest.raises(ValueError):
        ClaimSettings(claim_radius_m=0.0)
