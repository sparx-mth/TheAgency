"""Compact paired diagnostics; no scene assets or raw prompts leave the workstation."""
import csv
import gzip
import hashlib
import json
from itertools import zip_longest
from statistics import mean
from xml.sax.saxutils import escape

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import recording


def first_difference(paths):
    """Compare recorded decisions, not trajectories inferred from the final score."""
    with gzip.open(paths[0]) as left, gzip.open(paths[1]) as right:
        for t, pair in enumerate(zip_longest(left, right)):
            steps = [json.loads(line) if line else None for line in pair]
            actions = [step['decision']['action'] if step else 'finished' for step in steps]
            if actions[0] != actions[1]:
                states = [step['method']['state'] if step else 'finished' for step in steps]
                return f'first different action at {t}: OFF {actions[0]} ({states[0]}), ON {actions[1]} ({states[1]})'
    return 'no differing action recorded'


def breakdown(root, plan, ids, off, on):
    rows = []
    for kind, label in [('scene', lambda i: i.split('/')[0]), ('category',plan['targets'].get)]:
        for name in sorted(set(map(label,ids))):
            group = [i for i in ids if label(i)==name]
            for metric in ('success','spl','soft_spl','steps','path_m','dtg_m','wrong_stop','failed_stop','calls','vlm_s','wall_s','probed','gaps'):
                x,y = [mean(float(a[i][metric]) for i in group) for a in (off,on)]
                rows.append(dict(group=kind,name=name,pairs=len(group),mean_metric=metric,off=x,on=y,
                                 absolute=y-x,relative_pct=100*(y-x)/x if x else None))
    table(root/'breakdown.csv',rows,list(rows[0]))
    scenes = [r for r in rows if r['group']=='scene' and r['mean_metric']=='spl']
    scale = 480/max([.01]+[max(r['off'],r['on']) for r in scenes])
    chart = ['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="480">',
             '<rect width="100%" height="100%" fill="white"/><text x="20" y="25">SPL by scene: OFF (blue) and ON (green), %</text>']
    for n,row in enumerate(scenes):
        y = 40+n*39
        chart.append(f'<text x="10" y="{y+18}">{escape(row["name"])}</text>')
        for a, offset, color in [('off',0,'#205a95'),('on',15,'#167864')]:
            width = row[a]*scale
            chart.append(f'<rect x="155" y="{y+offset}" width="{width}" height="13" fill="{color}"/><text x="{160+width}" y="{y+offset+12}">{100*row[a]:.2f}</text>')
    (root/'scenes.svg').write_text('\n'.join(chart+['</svg>'])+'\n')


def table(path, rows, keys):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def export(root, plan, off, on, ids, metrics, stats):
    """Report matched costs, failure transitions and robustness to removing each scene."""
    breakdown(root, plan, ids, off, on)
    costs, paths = {}, {}
    for arm in ('off','on'):
        costs[arm] = {}
        for journal in sorted((root/arm).glob('*/shard_*/episodes.jsonl')):
            for line in journal.open():
                row = json.loads(line)
                eid = row['episode_id']
                rec = recording(journal.parent,eid)
                trace = json.loads((rec/'trace_summary.json').read_text())
                paths[arm,eid] = rec/'steps.jsonl.gz'
                sha = hashlib.sha256()
                with gzip.open(paths[arm,eid]) as stream:
                    for chunk in iter(lambda:stream.read(2**20),b''):
                        sha.update(chunk)
                if sha.hexdigest() != trace['steps_sha256']:
                    raise ValueError('Changed diagnostic trace: '+eid)
                policy = row['agent_info']['policy']
                em = policy.get('exploration_metrics') or {}
                latency = em.get('latency') or {}
                costs[arm][eid] = dict(
                    calls=trace['calls'], seconds=trace['seconds'], first_pruned=trace['first_pruned'],
                    pruning_reasons=trace['pruning_reasons'], retries=len(trace['recovered_retries']),
                    latency_ms={k: v['total_ms'] for k,v in latency.items() if isinstance(v,dict) and 'total_ms' in v},
                    stalls=em.get('no_translation_or_coverage_actions'),
                    fallback=policy.get('exploration_fallback',{}).get('stats',{}),
                    pruning=policy.get('frontier_gaps',{}))
        if set(costs[arm]) != set(ids):
            raise ValueError('Missing cost records: '+arm)
    (root/'costs.json').write_text(json.dumps(costs, allow_nan=False, separators=(',',':'))+'\n')
    totals = {}
    for key in sorted({k for a in costs.values() for x in a.values() for k in x['latency_ms']}):
        totals[key] = [sum(x['latency_ms'].get(key,0) for x in costs[a].values())/1000 for a in ('off','on')]
    totals['total_worker_seconds'] = [sum(a[i]['wall_s'] for i in ids) for a in (off,on)]
    for path in sorted({k for a in costs.values() for x in a.values() for k in x['seconds']}):
        totals['HTTP '+path] = [sum(x['seconds'].get(path,0) for x in costs[a].values()) for a in ('off','on')]
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.inference_trace import ASCENT_ROUTES
    for arm, records in costs.items():
        for route in ASCENT_ROUTES:
            if not any(row['calls'].get(route) for row in records.values()):
                raise ValueError(f'No live {route} calls in {arm}')
    effects = []
    for key,(x,y) in [(k,(v['off'],v['on'])) for k,v in metrics.items()] + list(totals.items()):
        effects.append(dict(metric=key,off=x,on=y,absolute=y-x,relative_pct=100*(y-x)/x if x else None))
    table(root/'effects.csv',effects,list(effects[0]))
    sensitivity = []
    for scene in sorted(plan['scenes']):
        subset = [i for i in ids if i.split('/')[0] != scene]
        sensitivity.append(dict(omitted=scene,n=len(subset),**{k+'_pp':100*mean(float(on[i][k])-float(off[i][k]) for i in subset) for k in ('success','spl')}))
    table(root/'leave_scene_out.csv',sensitivity,list(sensitivity[0]))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="410">',
           '<rect width="100%" height="100%" fill="white"/><text x="20" y="22">SPL change (pp), ON minus OFF, omitting each scene</text>',
           '<path d="M440 34V400" stroke="black"/>']
    scale = 210/max(.01,max(abs(x['spl_pp']) for x in sensitivity))
    for j,x in enumerate(sensitivity):
        y = 45+31*j
        d = x['spl_pp']*scale
        color = '#167864' if d>=0 else '#bc4420'
        svg.append(f'<text x="20" y="{y+14}">{escape(x["omitted"])}: {x["spl_pp"]:+.3f}</text><rect x="{440+min(0,d)}" y="{y}" width="{abs(d)}" height="18" fill="{color}"/>')
    (root/'sensitivity.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
    details = ['# Paired outcome audit', '', 'Observed differences, not causal attribution. All distances are metres. Times are worker seconds; latency counters overlap.', '', '![Scene sensitivity](sensitivity.svg)', '', '## Aggregate costs', '', '|Counter|OFF|ON|','|---|---:|---:|']
    details.extend(f'|{k}|{x:.2f}|{y:.2f}|' for k,(x,y) in totals.items())
    details.extend(['', '![Scene SPL](scenes.svg)', '', '## Outcome changes', '',
                    'Pruning and first action indices are zero-based. A split before the first prune is not evidence of a pruning effect. Live model answers can vary.', ''])
    fails = []
    for i in ids:
        a,b = off[i],on[i]
        transition = ('recovered' if b['success'] else 'regressed') if a['success'] != b['success'] else 'both failed'
        if a['success'] and b['success']:
            continue
        fails.append(dict(episode=i,target=plan['targets'][i],transition=transition,off=a['termination'],on=b['termination'],off_wrong_stop=a['wrong_stop'],on_wrong_stop=b['wrong_stop']))
        if transition != 'both failed':
            divergence = first_difference([paths[a,i] for a in ('off','on')])
            details.append(f"- `{i}` ({plan['targets'][i]}, {transition}): ON gaps {b['gaps']}/{b['probed']} probes; settled {b['cells_settled']} cells. ΔSPL {100*(b['spl']-a['spl']):+.3f} pp.")
            first = costs['on'][i]['first_pruned']
            details.append(f"  - First ON prune: {first if first is not None else 'none'}; {divergence}.")
            for arm,r in [('off',a),('on',b)]:
                details.append(f"  - {arm}: {r['termination']}, incorrect target STOP={r['wrong_stop']}, {r['steps']} actions, path {r['path_m']:.2f}, final distance {r['dtg_m']:.2f}, frontier calls {r['calls']} ({r['failed_calls']} failed), no-progress actions {costs[arm][i]['stalls']}.")
    if sum(x['transition']=='recovered' for x in fails)!=len(stats['to_success']) or sum(x['transition']=='regressed' for x in fails)!=len(stats['to_failure']):
        raise ValueError('Transition counts disagree with the paired test')
    table(root/'failures.csv',fails,['episode','target','transition','off','on','off_wrong_stop','on_wrong_stop'])
    (root/'audit.md').write_text('\n'.join(details).rstrip()+'\n')
    transition = plan.get('recorder_transition')
    note = ''
    if transition:
        kept = sum(len(p['ids']) for p in transition['prefixes'].values())
        note = (f"The initial {kept} OFF records use recorder revision `{transition['original_revision'][:10]}`. "
                'They are preserved byte for byte. An unscored interrupted spawn survey exposed a recorder-frame bug. '
                'Only recording.py changed in the entire application package; algorithms, data, models, scoring and '
                'all non-treatment settings are unchanged. No retained action used the affected paused-spawn path. '
                'See recorder-transition.json for per-shard boundaries and hashes, and experiment-resumed.json for the '
                'resume lock. For a new run use the repaired revision throughout, in an empty output directory.')
    (root/'reproduction.md').write_text(f'''# Reproduction

Source revision `{plan['revision']}`. Use a clean checkout with the MP3D v1 validation split and the workstation installations referenced in the launcher. Run `python3 scripts/run_mp3d_ascent_pruning_4090.py --check` and then `python3 scripts/run_mp3d_ascent_pruning_4090.py`. Both arms use live inference, so responses and timing need not be bitwise identical. `--report` requires the local raw recordings. No production default is changed.

Set `ASCENT_ROOT` to the recursive ASCENT 8f7bbf90 checkout and `ASCENT_PY` to its pinned interpreter. Use MobileSAM (`vit_t` at `{plan['release']['mobile_sam_revision']}`), the original D-FINE-X and Swin-T OGC releases, RAM++, BLIP-2 pretrain ITC, RedNet, Places365 and VLFM PointNav. The private Ollama install is for frontier scoring only. See control.json for the full common policy with the treatment removed. Apply off.json or on.json as indicated; experiment.json pins the source, runtime, model manifest and dataset file hashes. The OFF and ON validated files contain matched per-shard control hashes.

See [comparison](comparison.md), [paired failure investigation](audit.md), [costs](costs.json), [effects](effects.csv), [scene and category means](breakdown.csv) and [leave-one-scene-out sensitivity](leave_scene_out.csv). Relative changes are percentages of OFF, blank for zero denominators. Breakdown rates are fractions. Latency totals in effects are seconds. The paired permutation uses seed 17 with 100,000 sign flips; the 10,000 bootstrap draws use the repository's deterministic ss/spl and ss/sr seeds. See episodes.csv for the exact paired inputs. Raw steps.jsonl.gz, masks, map journals, trajectories, and worker logs stay on the workstation. No weights or MP3D assets are included.
{note}
'''.rstrip()+'\n')
