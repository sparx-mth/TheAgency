from types import SimpleNamespace

from sparx_agency.core.planning.object_search.frontier_views.score_ledger import RETIRED, ScoreLedger
from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings


def test_anchor_waits_for_view_and_keeps_history_after_retirement():
    ledger = ScoreLedger(lifecycle=LifecycleSettings(mode='anchor'))
    ledger.observe(1, [7])
    assert ledger.pending() == [7]
    assert ledger.due({7: SimpleNamespace(usable=False)}) == []
    ledger.observe(3, [7])
    views = {7: SimpleNamespace(usable=True)}
    assert ledger.due(views) == [7]
    ledger.mark_scored(7, 3, ['hall.jpg'], evidence={'probability': 0.6})
    ledger.observe(4, [])
    ledger.observe(5, [7])
    assert ledger.due(views) == ledger.upgradable() == []
    ledger.retire(7, 1, 6, 'reached')
    record = ledger.nodes[7]
    assert record.state == RETIRED and record.visited_step == 6
    assert record.wait_steps == 2
    assert record.history[0]['probability'] == 0.6


def test_upgrade_uses_image_quality_not_target_probability():
    ledger = ScoreLedger(lifecycle=LifecycleSettings(mode='upgrade'))
    ledger.observe(1, [7, 12])
    ledger.mark_scored(7, 1, ['a'], evidence=dict(quality=0.8, through=0.4, probability=0.01))
    ledger.mark_scored(12, 1, ['b'], evidence=dict(quality=0.1, through=0.4, probability=0.99))
    ledger.observe(2, [7, 12])
    assert ledger.upgradable() == [12]
    better = SimpleNamespace(usable=True, score=0.5, through_fraction=0.4)
    assert ledger.improved(12, better, (0.1, 0.4))
    assert not ledger.improved(12, better, (0.1, 0.6))


def test_three_view_requires_distinct_frames_appended_in_order():
    ledger = ScoreLedger(lifecycle=LifecycleSettings(mode='three_view'))
    ledger.observe(1, [7])
    ledger.mark_scored(7, 1, ['a'], evidence={'probability': 0.6})
    ledger.observe(2, [7])

    def accepts(*names):
        return ledger.improved(7, SimpleNamespace(usable=True, names=names), None)

    assert accepts('a', 'b')
    assert not accepts('a', 'a')
    assert not accepts('b', 'a')
    assert not accepts('a', 'b', 'c', 'd')
