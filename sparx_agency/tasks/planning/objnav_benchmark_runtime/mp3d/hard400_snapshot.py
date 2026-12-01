"""Portable report for common starts across ALL eight arms. Never estimate 400-start outcomes from incomplete arms."""
import argparse
import csv
import io
from pathlib import Path
import shutil
import time

import numpy as np

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired_report import paired
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_metrics import summary
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_plan import ARMS, DEFAULT_ROOT, MODELS, SIZE, key
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save


def rate_interval(before, after, field, draws=10000):
    """Change in pooled count per 100 frontier-follow actions. Bootstrap episode pairs within scene, not individual actions."""
    rng=np.random.default_rng(17); ids=sorted(before)
    samples=np.zeros((draws,4))
    for scene in sorted({i.split('/')[0] for i in ids}):
        vals=np.asarray([[before[i].get(field,0),before[i].get('follow',0),after[i].get(field,0),after[i].get('follow',0)]
                         for i in ids if i.split('/')[0]==scene],dtype=float)
        samples+=vals[rng.integers(len(vals),size=(draws,len(vals)))].sum(axis=1)
    samples=samples[(samples[:,1]>0)&(samples[:,3]>0)]
    if not len(samples): return None
    diff=100*(samples[:,2]/samples[:,3]-samples[:,0]/samples[:,1])
    return np.percentile(diff,[2.5,97.5]).tolist()


def paired_churn(before, after, effect):
    ci=rate_interval(before,after,'live_reversal'); ci_switch=rate_interval(before,after,'still_live_switch')
    lost=[i for i in before if before[i]['SR'] and not after[i]['SR']]
    gained=[i for i in before if after[i]['SR'] and not before[i]['SR']]
    rapid_lost=sum(after[i].get('live_reversal',0)>0 for i in lost)
    rapid_gained=sum(after[i].get('live_reversal',0)>0 for i in gained)
    if ci is None:
        advice='No eligible follow exposure for an estimate.'
    elif ci[0]>0 and (effect['delta_SR']<0 or effect['delta_SPL']<0) and rapid_lost:
        advice='A separate switch-margin ablation is warranted; never delay retirement handoffs.'
    elif ci[0]>0:
        advice='Rapid discretionary reversals increased, but this comparison does not establish an end-task penalty.'
    elif ci[1]<0:
        advice='Discretionary rapid reversals decreased; these data do not support additional damping.'
    else:
        advice='No clear increase in discretionary rapid reversals; do not introduce blanket damping.'
    return dict(rapid_live_delta_CI95_per100=ci,still_live_delta_CI95_per100=ci_switch,lost=len(lost),gained=len(gained),
                lost_with_candidate_live_reversal=rapid_lost,gained_with_candidate_live_reversal=rapid_gained,advice=advice)


def export(root, dest, require_complete=False):
    manifest=read(root/'experiment.json'); wanted=set(manifest['targets']); state=read(root/'status.json')
    audited={}; common=wanted.copy()
    for tag in MODELS:
        for arm in ARMS:
            data={}
            for path in (root/'audit'/key(tag)/arm).glob('*.json'):
                r=read(path); i=r['episode_id']
                if (i not in wanted or i in data or (r['model'],r['arm'],r['target'])!=(tag,arm,manifest['targets'][i])):
                    raise ValueError(f'foreign/duplicate result: {path}')
                data[i]=r
            common.intersection_update(data); audited[tag,arm]=data
    ids=sorted(common); n=len(ids); complete=n==SIZE and state['phase']=='complete' and read(root/'metrics.json')['complete']
    if require_complete and not complete: raise ValueError('not all 3,200 runs are verified')
    if not ids: raise ValueError('no common audited episode across all eight arms yet')
    dest.mkdir(parents=True,exist_ok=True); allrows=[]; out={}
    at=time.strftime('%FT%TZ',time.gmtime())
    lines=['# Hard-400 MP3D: paired visual frontier search', '',
         f"{'Final' if complete else 'Interim, NOT the final 400-start comparison'} at {at}. **{n} identical starts per arm** across all four models. "
         f"{state['completed']:,}/3,200 simulator runs in the latest heartbeat. GT target/stair perception upper bound.", '',
         '| VLM | Policy | SR | SPL | Commanded drift >1.5 m | Weak upgraded | Calls/100 actions | GT direction agreement |',
         '|---|---|---:|---:|---:|---:|---:|---:|']; analysis=[]
    def num(x): return 'n/a' if x is None else f'{x:.4f}'
    for tag in MODELS:
        group={a:{i:audited[tag,a][i] for i in ids} for a in ARMS}
        if any(group['baseline'][i]['controls']!=group['gain008'][i]['controls'] or
               group['baseline'][i]['model_digest']!=group['gain008'][i]['model_digest'] for i in ids):
            raise ValueError('unpaired controls or model')
        record=out[tag]={a:summary(group[a]) for a in ARMS}
        for arm in ARMS:
            s=record[arm]; allrows.extend(group[arm].values()); ds=s['drift_share']; name='Baseline' if arm=='baseline' else 'A+B, gain .08'
            lines.append(f"| {tag} | {name} | {s['SR']:.4f} | {s['SPL']:.4f} | {('n/a' if ds is None else f'{100*ds:.2f}%')} | "
                         f"{s['upgrades']}/{s['weak_first']} | {s['calls_per_100']:.2f} | {num(s['direction_concordance'])} |")
        if complete:
            delta=record['paired']=paired(*group.values()); c=record['churn']=paired_churn(*group.values(),delta)
            b,z=record['baseline'],record['gain008']
            analysis.append(f"- **{tag}:** ΔSR {delta['delta_SR']:+.4f}, ΔSPL {delta['delta_SPL']:+.4f}; {delta['wins']} gained, "
                f"{delta['losses']} lost. Still-live switches/100 follow {num(b['still_live_switch_per100'])} → {num(z['still_live_switch_per100'])}; "
                f"rapid live reversals/100 {num(b['live_reversal_per100'])} → {num(z['live_reversal_per100'])}, paired 95% delta interval "
                f"{c['rapid_live_delta_CI95_per100']}. {c['lost_with_candidate_live_reversal']}/{c['lost']} lost starts had a rapid live reversal. {c['advice']}")
    lines+=['','## Switching and end-task effects',*(analysis or ['Insufficient completed pairs for the pre-specified analysis. No damping decision yet.']), '',
            'Rates and intervals use paired episode units, not 3,200 independent starts. Selection deliberately used failures on older baseline runs; '
            'these estimates apply only to the hard cohort. GT directions never enter navigation. Forced ID changes at discovery are not oscillations. '
            'Switching associations are not causal. See `metrics.json` for counts, ties, measured denominators, service failures and paired intervals.']
    text=io.StringIO(); w=csv.DictWriter(text,fieldnames=sorted({k for r in allrows for k in r}),lineterminator='\n'); w.writeheader(); w.writerows(allrows)
    write_atomically(dest/'episodes.csv',text.getvalue().rstrip()); save(dest/'metrics.json',dict(complete=complete,as_of=at,common_pairs=n,models=out,ids=ids))
    for f in ('experiment.json','selection.meta.json'): shutil.copyfile(root/f,dest/f)
    write_atomically(dest/'comparison.md','\n'.join(lines)); print(f'{n} common measured starts per arm, {dest}/comparison.md')


def watch(root,dest):
    last=-1; until=read(root/'lease.json')['until']+900
    while time.time()<until:
        state=read(root/'status.json'); phase=state['phase']
        sets=[{p.name for p in (root/'audit'/key(tag)/arm).glob('*.json')} for tag in MODELS for arm in ARMS]
        n=len(set.intersection(*sets))
        if n and (n!=last or phase=='complete'):
            export(root,dest,require_complete=phase=='complete'); last=n
        if phase=='complete' or phase.startswith(('failed','paused','stopped')): return
        time.sleep(45)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--output',type=Path,required=True); mode=p.add_mutually_exclusive_group()
    mode.add_argument('--complete-only',action='store_true'); mode.add_argument('--watch',action='store_true'); args=p.parse_args()
    if args.watch: watch(args.root.resolve(),args.output.resolve())
    else: export(args.root.resolve(),args.output.resolve(),args.complete_only)


