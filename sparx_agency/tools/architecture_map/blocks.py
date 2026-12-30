"""Which code belongs to which block of the ZSON map.

The blocks themselves, and the data moving between them, are written by hand in
``model/zson.c4``. This table says where each block's code lives; everything
below the block level is read from those files.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]

_PLANNING = "sparx_agency/core/planning"
_SEARCH = _PLANNING + "/object_search"
_CLOSING = _SEARCH + "/closing"
_RUNTIME = "sparx_agency/tasks/planning/objnav_benchmark_runtime"

#: The package whose every file must be on the map.
COVERED_PACKAGE = _SEARCH

#: Block id in ``zson.c4`` -> its files, folders and file patterns, relative to the repo root.
BLOCKS: Dict[str, Tuple[str, ...]] = {
    "agent": (_PLANNING + "/objnav/agent", _PLANNING + "/objnav/action_converter"),
    "policy": (_SEARCH + "/policy.py", _SEARCH + "/settings.py", _SEARCH + "/interfaces.py",
               _SEARCH + "/route_memory.py", _CLOSING + "/factory.py", _RUNTIME + "/policy_factory.py",
               _RUNTIME + "/preset_services.py"),
    "frame_log": (_SEARCH + "/frame_log",),
    "perception": (_SEARCH + "/perception",),
    "world_model": (_SEARCH + "/world_model", "sparx_agency/core/localization/floor_atlas.py",
                    "sparx_agency/core/mapping/costmap/log_odds_grid.py"),
    "frontiers": (_PLANNING + "/exploration/frontier_ranking.py", _PLANNING + "/exploration/frontier_partitions"),
    "frontier_views": (_SEARCH + "/frontier_views",),
    "rpt_star": (_PLANNING + "/exploration/rpt_room_solver.py", _PLANNING + "/exploration/room_costs.py",
                 _PLANNING + "/routing/rpt_star"),
    "ascent": (_CLOSING + "/ascent_handoff.py", _RUNTIME + "/mp3d/ascent_native/pipeline.py",
               _RUNTIME + "/mp3d/ascent_native/reference.py", _RUNTIME + "/mp3d/ascent_native/environment.py",
               _RUNTIME + "/mp3d/ascent_native/evidence.py", _RUNTIME + "/mp3d/ascent_native/ground_truth.py"),
    "ascent_models": (_RUNTIME + "/mp3d/ascent_native/serve.py", "sparx_agency/core/mapping/detection/ascent*.py"),
    "closing": (_CLOSING + "/target_*.py", _CLOSING + "/approach_history.py", _CLOSING + "/bearing_followup.py",
                _CLOSING + "/local_view.py", _CLOSING + "/map_sight.py", _CLOSING + "/stop_criterion.py",
                _CLOSING + "/terminal_sidestep.py"),
    "ground_truth": (_RUNTIME + "/ground_truth",),
    "exploration": (_SEARCH + "/exploration",),
    "multifloor": (_SEARCH + "/multifloor",),
    "route_planner": (_PLANNING + "/planners/astar/weighted_planner_2d.py",
                      _PLANNING + "/planners/astar/cost_grid_2d.py", _PLANNING + "/planners/astar/algorithm_2d.py",
                      _PLANNING + "/planners/lattice"),
    "navigation": (_SEARCH + "/navigation", "sparx_agency/core/control/camera"),
    "alternatives": (_SEARCH + "/rooms", _SEARCH + "/falcon", _SEARCH + "/baselines",
                     _CLOSING + "/pigeon_*.py"),
}


def python_files(source: str, root: Path = REPO_ROOT) -> List[Path]:
    """The non-test Python files of one file, folder or file pattern.

    Raises:
        FileNotFoundError: The path is gone: the table above is out of date.
    """
    path = root / source
    if "*" in source:
        matches = sorted(root.glob(source))
        if not matches:
            raise FileNotFoundError("blocks.py names %s, which matches no file; update BLOCKS" % source)
        return matches
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError("blocks.py names %s, which does not exist; update BLOCKS" % source)
    return sorted(p for p in path.rglob("*.py")
                  if "tests" not in p.relative_to(root).parts and not p.name.startswith("test_"))


def block_files(root: Path = REPO_ROOT) -> Dict[str, List[Path]]:
    """Every block's files.

    Raises:
        ValueError: A file is in two blocks, or a file of the covered package is in none.
    """
    owner: Dict[Path, str] = {}
    files: Dict[str, List[Path]] = {}
    for block, sources in BLOCKS.items():
        files[block] = [path for source in sources for path in python_files(source, root)]
        for path in files[block]:
            if path in owner:
                raise ValueError("%s is in both %s and %s" % (path, owner[path], block))
            owner[path] = block
    missing = [str(p.relative_to(root)) for p in python_files(COVERED_PACKAGE, root)
               if p not in owner and p.name != "__init__.py"]
    if missing:
        raise ValueError("these files are on no block; add them to BLOCKS in blocks.py: %s" % ", ".join(missing))
    return files
