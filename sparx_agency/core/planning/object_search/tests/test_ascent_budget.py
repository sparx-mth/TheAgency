"""ASCENT budget STOPs are policy decisions, never evaluator overrides."""
import pytest

from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import at, pigeon_policy
from sparx_agency.core.planning.objnav.agent.headless_agent import HeadlessObjNavAgent
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A
from sparx_agency.core.planning.objnav.types.command import NavigationCommand


@pytest.mark.parametrize('limit', [1, 3, 500])
def test_only_final_slot_even_with_spawn_pending(limit, monkeypatch):
    """Drive the real conversion and safety path for the complete budget. O(limit)."""
    p, ep = pigeon_policy(method='ascent', max_steps=limit, detector=FakeDetector('chair', 0.))
    agent = HeadlessObjNavAgent(p, mp3d_label_mapper())
    agent.reset(ep)
    monkeypatch.setattr(p, '_spawn_priority', lambda obs: True)
    monkeypatch.setattr(p.building, 'visual_spawn_command', lambda obs: NavigationCommand.hold())
    actions = [agent.act(at(ep, i)).action for i in range(limit)]
    assert actions[-1] == A.STOP and A.STOP not in actions[:-1]
    assert p.plan(at(ep, limit - 1)).info['kind'] == 'last_step_stop'
    assert p.closing.counts['last_step_stops'] == 1 and not p.closing.counts['stops']
    assert not p.closing.forces_last_stop(limit)
    assert len(p.frame_log.records) == limit


def test_budget_preempts_active_approach_and_inspection_not_a_verified_stop():
    """Do not ask for a verdict or reuse a track on the last action. O(1)."""
    p, ep = pigeon_policy(method='ascent', max_steps=3, detector=FakeDetector('chair', .95))
    p.plan(at(ep, 0))
    assert not p.plan(at(ep, 1)).stop and p.closing.active
    end = p.plan(at(ep, 2, x=1.5))
    assert p.closing.verifier.calls == 0
    assert end.stop and end.info['kind'] == 'last_step_stop'
    assert not p.closing.locked and p.closing.track is None
    assert p.closing.trace['stop'] == 'last_step_stop'
    assert not p.closing.counts['stops'] and p.closing.phase != 'STOP'
    p.floor_guard.off_plane = True
    assert p.filter_action(at(ep, 2), A.STOP) == A.STOP
    assert p.filter_action(at(ep, 2), A.MOVE_FORWARD) == A.TURN_LEFT


def test_earlier_safety_halt_keeps_its_identity(monkeypatch):
    """The budget rule must not delay or relabel a safety STOP. O(1)."""
    p, ep = pigeon_policy(method='ascent', max_steps=2, detector=FakeDetector('chair', 0.))
    monkeypatch.setattr(p, '_spawn_priority', lambda obs: True)
    halt = NavigationCommand.stop_here({'kind': 'SAFE_HALT', 'target_confirmed': False})
    monkeypatch.setattr(p.building, 'visual_spawn_command', lambda obs: halt)
    command = p.plan(at(ep, 0))
    assert command.stop and command.info['kind'] == 'SAFE_HALT'
    assert not p.closing.counts['last_step_stops']
