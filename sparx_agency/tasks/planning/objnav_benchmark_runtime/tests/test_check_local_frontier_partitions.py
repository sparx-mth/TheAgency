"""The pinned membership of the locally designed partitions, and the checker that reads it under any interpreter."""
import numpy as np

from sparx_agency.core.planning.exploration.frontier_partitions import LOCAL
from sparx_agency.tasks.planning.objnav_benchmark_runtime import check_local_frontier_partitions as checker


def test_every_local_rule_draws_its_pinned_membership_and_the_checker_says_so(capsys):
    assert set(checker.PINNED) == set(LOCAL)
    found = checker.membership_digests()
    assert found == checker.PINNED
    # Three rules, three memberships: a wider frame draws fewer groups, a join across unknown other ones.
    assert found['opening_view'][0] > found['opening_visit'][0]
    assert len({digest for _, digest in found.values()}) == 3
    assert checker.main([]) == 0
    assert 'PASS: 60 maps at 2 resolutions' in capsys.readouterr().out


def test_a_rule_that_draws_anything_else_fails_the_check(monkeypatch, capsys):
    monkeypatch.setitem(checker.PINNED, 'body_visit', (checker.PINNED['body_visit'][0], '0' * 64))
    assert checker.main([]) == 1
    out = capsys.readouterr().out
    assert 'FAIL body_visit' in out and 'NOT the surveyed rule' in out and 'ok   opening_visit' in out
    assert checker.main(['--print']) == 0
    assert "'opening_visit': (1108, " in capsys.readouterr().out


def test_the_seeded_maps_are_the_same_every_time_and_hold_real_boundary():
    first, again = list(checker.seeded_maps()), list(checker.seeded_maps())
    assert len(first) == checker.MAPS
    assert all(np.array_equal(a, b) for one, two in zip(first, again) for a, b in zip(one, two))
    for frontier, free, unknown in first:
        assert frontier.sum() > 200 and not (free & unknown).any() and not (frontier & ~free).any()

