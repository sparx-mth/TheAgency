"""One fixed recorded trajectory per scene; test only the geometric quality-gain threshold, not SR/SPL."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings, ViewSettings
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_view_replay import SELECTED, Variant, replay


def probe(root):
    ids = json.loads((root/'ids.json').read_text())
    rows = {}
    for scene in sorted({i.split('/')[0] for i in ids}):
        i = min(i for i in ids if i.split('/')[0] == scene)
        rec = root/'anchor'/scene/'recordings'/hashlib.sha256(i.encode()).hexdigest()[:12]
        if not (rec/'metrics.json').exists():
            raise ValueError('incomplete anchor recording: ' + i)
        rows[i] = {}
        for gain in (.15, .08):
            run = replay(rec, camera='mp3d', variants=[Variant(SELECTED, ViewSettings())],
                         lifecycle=LifecycleSettings(mode='upgrade', score_gain=gain))
            ledger = run.ledgers[SELECTED]
            counts = Counter(steps=len(run.steps), first=sum(bool(r.history) for r in ledger.nodes.values()),
                             weak=sum(bool(r.history) and (r.history[0]['quality'] < .35 or r.history[0]['through'] < .10)
                                      for r in ledger.nodes.values()),
                             upgrades=sum(len(r.history)>1 for r in ledger.nodes.values()),
                             inventories_compared=sum(s['as_recorded'] is not None for s in run.steps),
                             inventories_matched=sum(s['as_recorded'] is True for s in run.steps))
            rows[i][str(gain)] = dict(counts)
            print(i, gain, dict(counts), flush=True)
    (root/'threshold_probe.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    probe(p.parse_args().root)
