"""Startup-only conversion of ASCENT train rows; never execute an external policy or import torch."""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from sparx_agency.core.common.file_digest import sha256_of
from sparx_agency.core.mapping.detection.ascent_releases import ASCENT_COMMIT
from sparx_agency.core.planning.object_search.multifloor.floor_priors import ROOMS, category_key
from sparx_agency.tasks.mapping.scene_graph.serve.provision_rednet import verify_checkout

SHEET = "mp3d_floor_object_possibility.xlsx"
GRAPH = "knowledge_graph.json"


def floor_rows(rows):
    columns = next(rows)
    required = ["category"] + ["train_floor%d_%d" % (n, rank) for n in (2, 3) for rank in range(1, n + 1)]
    if any(columns.count(name) != 1 for name in required):
        raise ValueError("MP3D worksheet lacks unique category/train columns")
    result = {}
    for values in rows:
        if all(v is None for v in values):
            continue
        row = dict(zip(columns, values))
        category = row["category"]
        if not isinstance(category, str) or not category.strip() or category_key(category) in result:
            raise ValueError("missing or duplicate MP3D category")
        target = result[category_key(category)] = {}
        for n in (2, 3):
            counts = [row["train_floor%d_%d" % (n, rank)] for rank in range(1, n + 1)]
            if any(v is None for v in counts):
                continue
            if any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 100 for v in counts):
                raise ValueError("invalid train percentage")
            if sum(counts):
                target[n] = [v / sum(counts) for v in counts]
    if not result:
        raise ValueError("empty MP3D worksheet")
    return result


def convert_sheet(path):
    """Run in the isolated service interpreter before preflight, not in the policy interpreter."""
    if path.name != SHEET:
        raise ValueError("only the MP3D worksheet is supported")
    from openpyxl import load_workbook
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return floor_rows(book.worksheets[0].iter_rows(values_only=True))
    finally:
        book.close()


def room_rows(graph):
    if graph.get("directed") is not True or not isinstance(graph.get("links"), list):
        raise ValueError("expected directed object-to-room links")
    rows = {}
    for link in graph["links"]:
        name, room, weight = link["source"], link["target"], link["weight"]
        if not isinstance(name, str) or not name or not isinstance(room, str):
            raise ValueError("invalid room association")
        if type(weight) not in (float, int) or not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("invalid room weight")
        if room not in ROOMS:
            continue
        row = rows.setdefault(name.lower().strip(), {})
        if room in row:
            raise ValueError("duplicate room link")
        row[room] = weight
    if not rows:
        raise ValueError("empty room table")
    return {key: {room: row.get(room, 0.) / sum(row.values()) for room in ROOMS}
            for key, row in rows.items() if sum(row.values())}


def mapping(path):
    data = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("REFERENCE_ROOMS", "DIRECT_MAPPING"):
                if name in data:
                    raise ValueError("duplicate taxonomy")
                data[name] = ast.literal_eval(node.value)
    direct = data["DIRECT_MAPPING"]
    if (tuple(data["REFERENCE_ROOMS"]) != ROOMS or not isinstance(direct, dict) or not direct
            or any(not isinstance(k, str) or v not in ROOMS for k, v in direct.items())):
        raise ValueError("unexpected ASCENT taxonomy")
    return direct


def load(directory, settings):
    if not settings.floor_prior and not settings.room_prior:
        return {}, {}
    directory = Path(directory).expanduser().resolve()
    tree = verify_checkout(directory.parent)
    if directory != tree / "statistic_priors":
        raise ValueError("use the pinned ASCENT statistic_priors directory")
    tables, files = {}, []
    if settings.floor_prior:
        sheet = directory / SHEET
        interpreter = os.environ.get("REDNET_PY") or os.environ.get("DETECTOR_PY") or sys.executable
        converted = subprocess.check_output([interpreter, "-m", __name__, str(sheet)], text=True)
        tables["floor"] = {k: {int(n): row for n, row in counts.items()} for k, counts in json.loads(converted).items()}
        files.append(sheet)
    if settings.room_prior:
        graph, taxonomy = directory / GRAPH, tree / "constants.py"
        tables["room"] = room_rows(json.loads(graph.read_text()))
        tables["mapping"] = mapping(taxonomy)
        files.extend((graph, taxonomy))
    return tables, dict(commit=ASCENT_COMMIT, files={f.name: sha256_of(f) for f in files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=Path)
    print(json.dumps(convert_sheet(parser.parse_args().sheet), allow_nan=False))
