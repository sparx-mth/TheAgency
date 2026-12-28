from unittest.mock import Mock

import pytest

from sparx_agency.core.planning.object_search.diagnostics import collect_diagnostics


def test_collect_named_snapshots_once():
    mapping, guard = Mock(), Mock()
    mapping.diagnostics.return_value = [{"floor_id": 0}]
    guard.diagnostics.return_value = {"blocked": 2}
    assert collect_diagnostics(floor_maps=mapping, spawn_floor_guard=guard, building=None) == {
        "floor_maps": [{"floor_id": 0}], "spawn_floor_guard": {"blocked": 2}, "building": None,
    }
    mapping.diagnostics.assert_called_once_with()
    guard.diagnostics.assert_called_once_with()


def test_provider_failure_is_not_silently_omitted():
    mapping = Mock()
    mapping.diagnostics.side_effect = RuntimeError("snapshot failed")
    with pytest.raises(RuntimeError, match="snapshot failed"):
        collect_diagnostics(floor_maps=mapping)
