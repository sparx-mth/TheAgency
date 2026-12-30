"""Post-hoc hard-400 measurements. Reuse 64-study metrics; nothing here is a policy input."""
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import frontier_paired_report as base
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_baseline_quality import measure
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_plan import ARMS, MODELS, folder, key
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save


def switches(trace, ledger):
    """Only adjacent frontier-owned decisions on the same floor. Reversal = A→B→A in ≤6 actions / ≤0.5 m walked."""
    counts = Counter()
    prev = change = None
    walked = 0.
    for r in trace:
        info = (r.get('command') or {}).get('info', {})
        i = info.get('frontier_id')
        if i is None:
            prev = change = None  # do not count target closing, recovery or a warm-up interruption
            continue
        step, floor = r['step'], r['method']['floor_id']
        xy = r['pose']['x'], r['pose']['y']
        if prev is None or prev[1:3] != (step-1, floor):
            change, walked = None, 0.
        else:
            old = prev[0]
            walked += math.dist(prev[3], xy)
            counts['adjacent_follow'] += 1
            if old != i:
                counts['switches'] += 1
                nodes = {n['id']: n for n in r['method']['search']['frontier_nodes']}
                record = ledger.get(str(old), {})
                live = (nodes.get(old, {}).get('state') == 'scored' and
                        all(record.get(k) is None or record[k] > step for k in ('visited_step','retired_step')))
                counts['still_live_switch' if live else 'forced_switch'] += 1
                if live and any(0 <= step-h['step'] <= 2 for n in (old,i) for h in ledger.get(str(n),{}).get('history',())[1:]):
                    counts['post_upgrade_switch'] += 1
                if change and change[0] == i and step-change[1] <= 6 and walked-change[2] <= .5 + 1e-8:
                    counts['rapid_reversal'] += 1
                    if live and change[3]:
                        counts['live_reversal'] += 1
                change = old, step, walked, live
        prev = i, step, floor, xy
    return counts


def canonical_config(run, tag, arm, spec, manifest, digest):
    """Validate the real worker, then compare ALL non-treatment fields within a model/shard."""
    cfg = run['config'].copy()
    if not manifest['revisions'][arm].startswith(run['git']):
        raise ValueError(f'wrong or dirty worker source: {run["git"]}')
    m = cfg['method'].copy(); identity = m['llm_identity']; llm = m['llm']
    if not (cfg['selected_episode_ids'] == spec['ids'] and cfg['seed'] == manifest['seed'] and cfg['starts_validated']
            and not cfg['excluded_unreachable_episode_ids'] and cfg['perception']=='ground-truth' and m['pipeline_variant']=='rpt'
            and m['publishable'] is False and m['segmentation']['enabled'] and cfg['recording']['enabled'] and not cfg['recording']['video']
            and identity['digest']==digest and identity['model']==identity['reasoning_model']==tag and set(identity['models'])=={tag}
            and identity['models'][tag]['digest']==digest and llm['model']==tag and not m.get('llm_answers')
            and (not tag.startswith('gemma4:') or llm.get('vision_think') is False)):
        raise ValueError(f'wrong cohort, service identity or recording profile: {tag} {arm} {spec}')
    m['adaptation'] = m['adaptation'].copy(); m['frontier_search'] = m['frontier_search'].copy()
    lifecycle = m['frontier_search'].pop('lifecycle', None)
    if m['adaptation'].pop('frontier_lifecycle', None) != lifecycle:
        raise ValueError('inconsistent lifecycle settings')
    if (arm=='baseline' and lifecycle is not None) or (arm=='gain008' and not (lifecycle and lifecycle['mode']=='upgrade'
            and lifecycle['score_gain']==.08 and lifecycle['route_probability_floor']==0 and lifecycle['max_scores']==2)):
        raise ValueError('not the specified baseline/gain-.08 treatment')
    cfg['method'] = m
    for field in ('source_sha256','policy'):  # source fingerprint and duplicate, policy-specific config
        cfg.pop(field)
    return hashlib.sha256(memoryview(json.dumps(cfg,sort_keys=True).encode('utf-8'))).hexdigest()


def analyze(root, tag, arm, spec, manifest, digest):
    """Analyze a completed shard, checkpointing each episode before proceeding. No rendering, inference or policy replay."""
    out = folder(root,tag,arm,spec); audit = root/'audit'/key(tag)/arm
    audit.mkdir(exist_ok=True,parents=True)
    cfg = read(out/'run.json'); controls=canonical_config(cfg,tag,arm,spec,manifest,digest)
    m = cfg['config']['method']; policy = m['frontier_search'].get('lifecycle',{})
    records = list(base.rows(out/'episodes.jsonl'))
    if (len(records)!=len(spec['ids']) or [r['episode_id'] for r in records] != spec['ids'] or not (out/'summary.json').is_file()):
        raise ValueError(f'incomplete or reordered shard: {out}')
    todo=[]
    for r in records:
        i=r['episode_id']; name=hashlib.sha256(i.encode()).hexdigest()[:12]; path=audit/(name+'.json')
        if r['agent_error'] or r['termination']=='agent_error' or r['target_category']!=manifest['targets'][i] or r['scene_id']!=spec['scene']:
            raise ValueError(f'invalid episode: {out} {i}')
        if path.exists():
            old=read(path)
            if (old['episode_id'],old['controls'],old['model_digest'],old['SR'],old['SPL'])!=(i,controls,digest,int(r['success']),r['spl']):
                raise ValueError(f'stale audit: {path}')
        else:
            todo.append((r,out/'recordings'/name,path))
    if not todo:
        return
    data=Path.home()/'datasets'; protocol=base.protocol_for('v1')
    ds=base.MP3DDataset(data/'objectnav/mp3d/v1/val',data/'scene_datasets',protocol,full=False,scenes=[spec['scene']])
    sim=base.open_pathfinder(ds.scene_assets(ds.episodes[spec['ids'][0]])[0]); queries={}
    try:
        for r,rec,path in todo:
            ep=ds.episodes[r['episode_id']]
            if ep.goals_key not in queries:
                queries[ep.goals_key]=base.direction_query(sim.pathfinder,base.view_point_positions(ds.goals_for(ep)))
            log=rec/'steps.jsonl'; fs=r['agent_info']['policy']['frontier_search']
            metrics=base.episode_stats(r,base.rows(log),queries[ep.goals_key],policy,m['adaptation']['map_resolution_m'])
            metrics.update(switches(base.rows(log),fs['nodes']))
            if arm=='baseline':
                weak=measure(rec,m['adaptation'],protocol.camera())
                metrics.update(weak_first=weak.get('weak',0),weak_unmatched=weak.get('unmatched',0),scored_ids=weak.get('submitted',0))
            metrics.update(controls=controls,model=tag,model_digest=digest,arm=arm)
            save(path,metrics)
    finally:
        sim.close()


def summary(records):
    stats=base.describe(list(records.values()))
    total=lambda k: sum(r.get(k,0) for r in records.values())
    for k in ('switches','adjacent_follow','still_live_switch','forced_switch','post_upgrade_switch','rapid_reversal','live_reversal','weak_unmatched'):
        stats[k]=total(k)
    for k in ('still_live_switch','rapid_reversal','live_reversal'):
        stats[k+'_per100']=100*total(k)/stats['follow'] if stats['follow'] else None
    return stats


def fmt(v):
    return '—' if v is None else f'{v:.4f}'


def publish(root, manifest, final=False):
    """Publish only the intersection of audited IDs within each model. Raw data and incomplete coverage stay visible."""
    lines=['# Hard-400 MP3D: four paired VLMs','', 'Complete verified comparison.' if final else
           '**In progress.** Metrics use matching, audited starts within each model only. Interim model rows may cover different starts; do not rank them or interpret them as n=400.',
           '', '| Model | Policy | Pairs / 400 | SR | SPL | Command drift >1.5 m | Weak upgraded | Calls/100 actions | GT direction agreement | Still-live switches/100 follow | Rapid reversals/100 follow |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    results={}; export=[]; deltas=[]
    for tag in MODELS:
        by={a:{} for a in ARMS}
        for a,bucket in by.items():
            for f in (root/'audit'/key(tag)/a).glob('*.json'):
                r=read(f); i=r['episode_id']
                if i in bucket or manifest['targets'].get(i)!=r['target'] or (r['model'],r['arm'])!=(tag,a):
                    raise ValueError(f'duplicate/foreign audit {f}')
                bucket[i]=r
        common=sorted(set(by[ARMS[0]]) & set(by[ARMS[1]])); n=len(common)
        if final and n!=manifest['n']:
            raise ValueError(f'missing verified pairs for {tag}: {n}')
        if any(by['baseline'][i]['controls'] != by['gain008'][i]['controls'] or
               by['baseline'][i]['model_digest'] != by['gain008'][i]['model_digest'] for i in common):
            raise ValueError(f'non-treatment conditions differ: {tag}')
        model=results[tag]={'pairs':n,'audited':{a:len(v) for a,v in by.items()}}; pair={}
        for a in ARMS:
            row=[tag,'Baseline' if a=='baseline' else 'A+B gain .08', f'{n}/{manifest["n"]}']; pair[a]={i:by[a][i] for i in common}
            if n:
                s=model[a]=summary(pair[a]); export.extend(pair[a].values()); ds=s['drift_share']
                row.extend([fmt(s['SR']),fmt(s['SPL']),'—' if ds is None else f'{100*ds:.2f}%',
                            f"{s['upgrades']}/{s['weak_first']}",f"{s['calls_per_100']:.2f}",fmt(s['direction_concordance']),
                            fmt(s['still_live_switch_per100']),fmt(s['rapid_reversal_per100'])])
            else: row.extend(['—']*8)
            lines.append('| '+' | '.join(row)+' |')
        if n:
            delta=model['paired']=base.paired(pair['baseline'],pair['gain008'])
            deltas.append(f"- {tag}: ΔSR {delta['delta_SR']:+.4f}, ΔSPL {delta['delta_SPL']:+.4f}, gains/losses {delta['wins']}/{delta['losses']}; "
                          f"paired 95% intervals {delta['CI95_SR']} / {delta['CI95_SPL']}.")
    if final:
        lines += ['', '## Paired effects', *deltas, '', '## Is switching excessive?']
        for tag,m in results.items():
            b,c=m['baseline'],m['gain008']; losses=[r for r in export if r['model']==tag and r['arm']=='gain008' and not r['SR']]
            fastloss=sum(r.get('live_reversal',0)>0 for r in losses)
            lines.append(f"- {tag}: still-live switches {b['still_live_switch']}→{c['still_live_switch']}; "
                         f"forced changes {b['forced_switch']}→{c['forced_switch']}; rapid still-live reversals per 100 follow "
                         f"{fmt(b['live_reversal_per100'])}→{fmt(c['live_reversal_per100'])}; {c['post_upgrade_switch']} "
                         f"still-live changes within two steps of an upgrade, {fastloss}/{len(losses)} candidate failures with a rapid still-live reversal.")
            elevated=(c['live_reversal_per100'] or 0)>(b['live_reversal_per100'] or 0) and fastloss>0
            lines.append('  '+('Test a short switch margin on a **separate** cohort; do not damp retirement.' if elevated else
                                'No evidence here for blanket switch dampening.'))
    lines+=['','Ground-truth perception upper bound; same-floor failure-enriched subset, not full val. Older runs select the cohort only. '
            'GT directions are evaluated after flight. Churn counts switches on consecutive frontier-owned steps only. Still-live is a proxy '
            '(still listed, scored and unvisited), not proof the old A* path was safe. A rapid reversal is A→B→A within six steps and ≤0.5 m walked. '
            'The churn comparison is observational; it cannot establish that damping causes higher SR/SPL. See metrics.json for denominators and unmatched baseline views.']
    if export:
        text=io.StringIO(); w=csv.DictWriter(text,fieldnames=sorted({k for r in export for k in r}),lineterminator='\n'); w.writeheader(); w.writerows(export)
        write_atomically(root/'paired_episodes.csv',text.getvalue().rstrip())
    save(root/'metrics.json',dict(complete=final,models=results)); write_atomically(root/'comparison.md','\n'.join(lines))
    return results
