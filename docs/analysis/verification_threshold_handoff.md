# MP3D verification threshold — paused 2026-12-15

**Restart calibration on Qwen3-VL 8B Instruct. Do not transfer a 3B cutoff or resume a 3B journal.** The score changed scale; the evidence does **not** establish that raising 0.15 fixes incorrect STOPs. Base: `integration/objectnav-nadav` at `bb28611d`. Laptop logs only: `~/objnav_benchmark/verification_scale_20261215/` (plan, audit, recordings and pilot labels).

## What 0.15 gates

- [ASCENT](https://github.com/Zeying-Gong/ascent/blob/8f7bbf906c8433a47c4d2c46a268cd1258c4057c/ascent/map_controller.py#L770-L776) thresholds the first whole-frame BLIP-2 image/text cosine (`match_head="itc"`, not the ITM softmax). `3ba4d193` retained 0.15 for JSON; `3a2801f6` switched to per-instance evidence.
- [ascent_verifier.py:15–55](../../sparx_agency/core/planning/object_search/closing/ascent_verifier.py#L15) asks the shared VLM about a crop + red-boxed scene. [LLMClient](../../sparx_agency/core/mapping/topology/llm_client.py#L285) parses generated text; [frontier_probability](../../sparx_agency/core/planning/object_search/frontier_views/scoring.py#L52) accepts only a number in [0,1]. No token logprobs, softmax or fitted calibration. Errors yield no score.
- [Candidate.verified](../../sparx_agency/core/planning/object_search/closing/ascent_tracks.py#L32) tests non-null `score >= MATCH_THRESHOLD`. There is **no** threshold flag/preset key. Override both the verifier constant and its imported copy in `ascent_tracks` before constructing each policy. [preset_services.py:116–137](../../sparx_agency/tasks/planning/objnav_benchmark_runtime/preset_services.py#L116) records `config.method.ascent_closing.match_threshold`. The separate 0.15 **metres** at `ascent_tracks.py:67` is association, not confidence.
- [Closing](../../sparx_agency/core/planning/object_search/closing/ascent_closing.py#L110-L151) can approach before confirmation. Two rejected views can release the track. Target STOP needs a verified lock ≤6 steps old **and** either range ≤0.60 m or a [forward stall](../../sparx_agency/core/planning/object_search/closing/ascent_motion.py#L46) under 1 m with <0.10 m progress. Stored sightings also require map visibility. MP3D scores STOP within 0.10 m geodesic of a published **viewpoint**, not distance to the object surface.

## Evidence so far

**Historical:** [native 8B](../../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/results/mp3d_ascent_fixed698/README.md) on 698 prior losses: 130 successes, SPL 0.0650; 292/422 target STOPs incorrect (265 >1 m away). The export has 2,777 accepted / 2,410 rejected checks, not scores. Older CogNav 7B service vs GT: 120 vs 279 successes/500, 156 vs 28 failed STOPs. Neither measures false acceptance. Do not pool other prompts or GT with real detections.

**Laptop `qwen2.5vl:3b`, context 4096, seed 17.** No agent/VLM errors in completed rows. Calls = frontier + verifier attempts.

| Run | Successes | SPL | Wrong target STOPs | Timeouts | Calls |
|---|---:|---:|---:|---:|---:|
| GT100 integration | 47/100 | .1399 | 1 | 52 | 3211 + 1795 |
| GT100 different warmup | 47/100 | .1389 | 0 | 53 | 3426 + 2167 |
| Real pilot .15 | 6/12 | .1385 | 5 | 1 | 137 + 91 |
| Real .15 vs .95, **each** | 2/8 (25%) | .0881 | 2 | 4 | 285 + 31 = 316 |
| Real 1.00 stress, **different incomplete subset** | 3/10 | .0769 | 1 | 6 | 448 + 259 |

- GT100 scores **0/.90/.99/1**: 1469/6/245/75 (warmup 1855/8/234/70). Successful integration STOPs: 24 at .99, 23 at 1. Cabinet `8194nk5LbLH/000126` stopped incorrectly at step 239 using track 8's step-236 full-frame box: **.99**, measured 0.365 m vs evaluator 8.982 m. A .95 gate would not veto it.
- Pilot scores **0/.99/1**: goal-box matches 27/14/3, nonmatches 18/25/4. Every tested cutoff .15–.99 accepted 17/44 matches and **29/47 nonmatches (61.7%)**; 1.00 accepted 3/44 and 4/47. Five wrong STOPs scored .99 (3) or 1 (2), all with zero published goal pixels. Two successful STOPs also had zero: matching and navigation success are distinct.
- **8/32 paired** in `8194nk5LbLH` and `QUCTc6BB5sX`: .15 and .95 gave identical starts, 2,392 actions and 31 replies (18/11/2 at 0/.99/1) per arm. Both wrong STOPs scored .99 (chair `/000113`, picture `/000167`, respectively). Validation labels were not computed. No validation false-accept estimate or 8B conclusion.

## Office RTX 4090 — start fresh, then resume only the same 8B run

Use an idle [office workstation](../../scripts/run_mp3d_ascent_pruning_4090.py) with MP3D v1 val + semantic assets under `~/datasets`, [native loaders and weights](../../sparx_agency/tasks/mapping/scene_graph/serve/README.md#ascents-mp3d-detector-pair), `mobile_sam.pt`, and Ollama 0.40.18 with `qwen3-vl:8b-instruct` (digest `70e58e37beb1…`) under `~/models/objnav`. Free ports: 11461/18293/18296. From the office clone root in Bash:

```bash
set -euo pipefail
git fetch origin
git worktree add --detach ../verification-8b origin/docs/verification-threshold-handoff-nadav
cd ../verification-8b
unset PYTHONOPTIMIZE PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD"
H="$HOME/miniconda3/envs/objnav-habitat/bin/python"
R="$PWD/runs/verification_8b_v1"; mkdir -p "$R"
sed -n '/^```python$/,/^```$/p' docs/analysis/verification_threshold_handoff.md | sed '1d;$d' > "$R/office.py"
"$H" "$R/office.py" check
"$H" -u "$R/office.py" pilot    | tee -a "$R/pilot.log"
"$H" -u "$R/office.py" validate | tee -a "$R/validate.log"
```

**Resume:** rerun the block from the office clone, omitting `git fetch` and `git worktree add`. Finished scenes are skipped and audited; unfinished ones use `--resume`. Use a new `R` for changed inputs. Inspect `$R/choice.json`, `$R/{pilot,validate}.log` and `$R/validate/<cut>/audit.json`. This imports service helpers, **not** the pruning study. Fixed: CogNav CC, rigid RPT*, Hybrid A*, ASCENT closing/STOP, native D-FINE-X (.80), Grounding DINO (.40), CPU MobileSAM, context 8192, temperature 0, seed 17, 500 actions.

Pilot: 6 prior successes + 6 prior wrong STOPs. Freeze the cutoff with greatest false-accept reduction losing ≤5 percentage points matched acceptance; ties favor more matches then proximity to .95. No improvement → .95 sensitivity only. Validate against .15 in eight other scenes (one early previous success, one early incorrect STOP, two seeded starts per scene). **Not** full-val estimates. Compare SR/SPL, incorrect target STOPs, timeouts, verifier + frontier calls, paired wins/losses and false acceptance (accepted nonmatches / all nonmatches). Check scores against published goal boxes at **capture** time by independent action replay, not repeated held scores or episode success. IoU ≥.50 is a proxy: partial boxes and same-class non-goals can fail it.

<details><summary>Self-contained office runner extracted above (no laptop files or policy edits)</summary>

```python
import sys, subprocess, json, hashlib, os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from time import sleep
import numpy as np
from scripts import run_mp3d_ascent_pruning_4090 as w
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import run, gt_yolo_diagnostics as gt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import recorded_start
from sparx_agency.core.planning.object_search.closing import ascent_tracks, ascent_verifier

if not __debug__: raise RuntimeError('Run without -O; the checks are mandatory')
mode = sys.argv[1]
if mode == 'worker':
    t = float(sys.argv[2])
    ascent_verifier.MATCH_THRESHOLD = ascent_tracks.MATCH_THRESHOLD = t
    probe = ascent_tracks.Candidate(1, np.zeros(3), score=t)
    assert probe.verified
    probe.score = t - 1e-6
    assert not probe.verified
    sys.exit(run.main(sys.argv[3:]))
assert mode in ('check', 'pilot', 'validate')
root = w.ROOT = Path(__file__).resolve().parent
rt, data = w.rt, Path.home()/'datasets'
val, scenes = data/'objectnav/mp3d/v1/val', data/'scene_datasets'
pilot = {'2azQ1b91cZZ':[1,3,25,26,27], 'EU6Fwq7SyZv':[28,72,79,152,163], 'pLe4wQe7qrG':[84,133]}
test = {'8194nk5LbLH':[113,123,135,191], 'QUCTc6BB5sX':[0,47,167,192], 'TbHJrupSAjP':[7,96,106,171],
        'X7HyMhZNoso':[95,132,134,153], 'Z6MFQCViBuw':[14,178,181,197], 'oLBMNvg9in8':[81,114,163,179],
        'x8F5xyUWy9e':[22,23,50,152], 'zsNo4HB9uLZ':[100,148,169,183]}
def ids(s): return [f'{s}/{i:06}' for i in {**pilot, **test}[s]]
ds = run.MP3DDataset(val, scenes, run.protocol_for('v1'))
assert not run.ground_truth_issues(ds) and w.MODEL == 'qwen3-vl:8b-instruct'
model = w.read(w.MP3D/'results/mp3d_ascent_fixed698/summary.json')['model_digest']
source = w.ab.source_fingerprint(w.REPO/'sparx_agency')
w.lock_value(root/'plan.json', dict(pilot=pilot, test=test, model=model, source=source, dataset=ds.manifest(),
                                    runner=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
env = w.environment()
for f in (w.HAB, rt.BIN, w.DETECT_PY, w.ASCENT_PY, env['DFINE_MODEL'], env['OPEN_MODEL'], env['SAM_WEIGHTS']):
    assert Path(f).is_file(), f
rt.manifest_sha256(w.MODEL)
rt.require_idle_ports((rt.PORT,*w.PORTS))
if mode == 'check': sys.exit(0)
cases = pilot if mode == 'pilot' else test
cuts = [.15] if mode == 'pilot' else [.15, w.read(root/'choice.json')['cut']]
jobs = [(s,t,root/mode/str(t)/s) for n,s in enumerate(cases) for t in (cuts if n%2==0 else cuts[::-1])]
with ExitStack() as stack:
    log = stack.enter_context((root/'services.log').open('a'))
    stack.enter_context(rt.private_server(w.REPO,w.MODEL,env,log))
    assert w.warm(env) == model
    total,_,free=rt.memory(); used,ram=rt.ram_sample()
    assert w.capacity(total,free,ram-used,len(os.sched_getaffinity(0)),1)==1, 'Insufficient GPU or host memory'
    def serve(name, port, device, args):
        py = w.ASCENT_PY if device=='cuda:0' else w.DETECT_PY
        cmd = [py,'-u','-m','sparx_agency.tasks.mapping.scene_graph.serve.'+name+'_server',
               '--host','127.0.0.1','--port',str(port),'--device',device,'--torch-threads','4',*args]
        proc = stack.enter_context(rt.managed(cmd,env=env,stdout=log,stderr=subprocess.STDOUT))
        for _ in range(300):
            assert proc.poll() is None, 'Check services.log'
            try: return rt.api('/health',port=port)
            except OSError: sleep(1)
        raise TimeoutError(name)
    vocab = ','.join(run.detector_vocabulary('rpt',run.mp3d_label_mapper()))
    serve('detection',18293,'cuda:0',['--backend','ascent','--classes',vocab,'--allow-shared-gpu',
          '--dfine-model',env['DFINE_MODEL'],'--model',env['OPEN_MODEL'],'--dfine-conf','.80','--conf','.40'])
    serve('segmentation',18296,'cpu',['--model',env['SAM_WEIGHTS']])
    for s,t,d in jobs:
        if (d/'summary.json').exists(): continue
        cmd = [w.HAB,'-u',__file__,'worker',str(t),'--agent','rpt','--perception','service','--detector-backend','ascent',
               '--policy-config',run.ASCENT_PRESET,'--clustering-block','cognav_cc','--seed','17','--allow-shared-gpu',
               '--detector-url','http://127.0.0.1:18293','--segmenter-url','http://127.0.0.1:18296','--segmentation',
               '--episodes-dir',val,'--scenes-dir',scenes,'--scenes',s,'--episode-ids',*ids(s),
               '--validate-starts','--record-log-only','--output',d]
        subprocess.run(cmd+(['--resume'] if (d/'run.json').exists() else []),env=env,check=True)

rows, scores, controls = {t:{} for t in cuts}, {t:[] for t in cuts}, {}
for s,t,d in jobs:
    meta = w.read(d/'run.json'); cfg = meta['config']; m = cfg['method']
    assert meta['finished_utc'] and cfg['selected_episode_ids']==ids(s) and cfg['source_sha256']==source
    assert m['llm_identity']['digest']==model and m['llm']['num_ctx']==8192 and not m['ground_truth_semantics']
    assert m['detector']['metadata']['backend']=='ascent' and m['segmenter']['model']=='mobile_sam.pt'
    assert m['target_closing']['method']=='ascent' and m['kinematic']['enabled'] and cfg['seed']==17
    life=m['frontier_search']['lifecycle']
    assert (life['partition'],life['mode'],life['commitment'],life['micro_frontier_pruning'])==('cognav_cc','anchor','rigid',False)
    assert m['ascent_closing'].pop('match_threshold')==t and cfg==controls.setdefault(s,cfg)
    replay = gt.ReferenceReplay(run.MP3DDataset(val,scenes,ds.protocol,full=False,scenes=[s]),17,0)
    try:
        for r in map(json.loads,(d/'episodes.jsonl').read_text().splitlines()):
            i = r['episode_id']; assert i in ids(s) and i not in rows[t] and not r['agent_error'] and ds.episodes[i].category==r['target_category']
            start = recorded_start(d,i,s,r['target_category']); gt.check_pose(start,controls.setdefault(i,start))
            p = r['agent_info']['policy']; c = p['target_closing']; assert not c['verifier_errors'] and not p['exploration_fallback']['stats']['failures']
            rows[t][i] = [int(r['success']),r['spl'],int(r['stop_called'] and c['active'] and c['phase']=='STOP' and not r['success']),
                          int(r['termination']=='step_limit'),p['frontier_search']['calls'],c['verifier_calls']]
            obs = replay.begin(i); boxes = []; before = len(scores[t])
            for k,z in enumerate(map(json.loads,(gt.recording(d,i)/'steps.jsonl').read_text().splitlines())):
                assert k==z['step']==obs.step
                gt.check_pose([getattr(obs.pose,x) for x in gt.POSE_FIELDS],[z['pose'][x] for x in gt.POSE_FIELDS])
                boxes.append(replay.boxes(obs)); tr=z['method']['target_closing']['trace']; q=tr.get('verification')
                if isinstance(q,dict) and tr['step']==k:
                    hit=any(gt.iou(q['bbox'],b)>=gt.MATCH_IOU for b,_ in boxes[q['capture_step']])
                    assert (q['score']>=t)==(q['result']=='accepted')
                    scores[t].append([i,k,hit,q['score']])
                obs=replay.env.step(gt.DiscreteAction[z['decision']['action']])
            assert replay.env.episode_over and len(boxes)==r['steps'] and len(scores[t])-before==c['verifier_calls']
    finally: replay.env.close()
    assert all(i in rows[t] for i in ids(s))
def counts(t,u): return tuple(sum(hit==label and x>=u for _,_,hit,x in scores[t]) for label in (True,False))
for t in cuts:
    a,b,c,d,e,f=zip(*rows[t].values()); print(t,'SR SPL wrong limits frontier verifier',mean(a),mean(b),sum(c),sum(d),sum(e),sum(f))
    tp,fp=counts(t,t); pos,neg=counts(t,0)
    print('TP FP / match nonmatch',(tp,fp),(pos,neg),'FAR',fp/neg if neg else None,'score bins',Counter((h,x) for _,_,h,x in scores[t]))
    w.save(root/mode/str(t)/'audit.json',dict(episodes=rows[t],queries=scores[t]))
if mode=='pilot':
    pos,neg=counts(.15,0); assert pos and neg
    tp,fp=counts(.15,.15); eligible=[]
    for u in [.5,.8,.9,.95,.99]:
        a,b=counts(.15,u); print('pilot cutoff, TP, FP',u,a,b)
        if b<fp and tp-a<=.05*pos: eligible.append((b,-a,abs(u-.95),u))
    choice=dict(cut=min(eligible)[-1] if eligible else .95, sensitivity_only=not eligible)
    w.lock_value(root/'choice.json',choice); print(choice)
else:
    a,b=map(rows.get,cuts); assert a.keys()==b.keys() and len(a)==32
    print('paired success changes',Counter(b[i][0]-a[i][0] for i in a))
```

</details>
