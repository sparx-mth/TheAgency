#!/usr/bin/env python3
"""Office RTX 4090: run or resume 2 × 2,195 MP3D val episodes.

From TheAgency: python3 scripts/run_mp3d_ascent_pruning_4090.py
--check validates data and policy arguments without GPU inference. --status reads
checkpoints. --report rebuilds the final comparison without starting services.
Requires ASCENT_ROOT, the release ASCENT_PY environment and the office Ollama install.
"""
from __future__ import annotations

import argparse
import hashlib
import csv
import fcntl
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from collections import Counter

SCRIPT = Path(__file__).resolve()
REPO = next(p for p in (*SCRIPT.parents, Path.cwd(), Path.home()/'GIT/TheAgency')
            if (p/'sparx_agency/tasks/planning/objnav_benchmark_runtime').is_dir())
HAB = Path(os.environ.get('ASCENT_PY') or Path.home()/'miniconda3/envs/ascent_nav/bin/python').expanduser()
if __name__ == '__main__' and HAB.is_file() and not HAB.samefile(sys.executable):
    os.execv(HAB, [str(HAB), '-u', str(SCRIPT), *sys.argv[1:]])
sys.path.insert(0, str(REPO))

import numpy as np
from pruning_integrity import recover, release_lock, require_control, verify_trace
from pruning_recorder_migration import BOUNDARY, attach_transition, control_lock, shard_plan
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import micro_frontier_ab as ab
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.reference import (
    checkout, load_reference, verify_model_files)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import compact, digest, read, require, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.shard_plan import plan_shards
from sparx_agency.core.mapping.detection.ascent_releases import RELEASES
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import recording

rt = ab.rt
MP3D = REPO/rt.MP3D
ROOT = REPO/'runs/mp3d_val_ascent_lab031_cognav_pruning_4090'
MODEL = 'qwen3-vl:8b-instruct'
BLOCK = 'cognav_cc'
ARMS = ('off', 'on')
COUNT = 2195
CHUNK = 20
PORTS = (18293,)
DETECT_MIB = 8192  # One serial host, including BLIP-2 and RAM++.
WORKER_MIB = max(rt.PROFILE.renderer_mib, 2048)  # Each renderer also owns RedNet, Places and PointNav.


def lock_value(path, value):
    if path.exists():
        require(read(path) == value, f'Cannot mix different inputs: {path}')
    else:
        save(path, value)


def prepare(*, inspect_only=False):
    root = checkout()
    _, _, native = load_reference(root)
    require(native['packages']['profile'] == 'release', 'Office runs require the pinned release environment')
    verify_model_files(root)
    data = Path.home()/'datasets'
    ds = ab.run.MP3DDataset(data/'objectnav/mp3d/v1/val', data/'scene_datasets',
                           ab.run.protocol_for('v1').with_split('val').with_ascent_runtime())
    ids = list(ds.episode_ids())
    targets = {i: ds.episodes[i].category for i in ids}
    counts = Counter(i.split('/')[0] for i in ids)
    require(len(ids) == len(targets) == COUNT and len(counts) == 11 and len(set(targets.values())) == 21,
            'Expected the complete MP3D v1 val split (2195 starts, 11 scenes, 21 targets)')
    preset = read(MP3D.parent/'presets/ascent.json')
    require(preset['segmentation'] and preset['target_closing']['method'] == 'ascent', 'Wrong ASCENT preset')
    for arm in ARMS:
        cfg = dict(preset, frontier_lifecycle={**preset.get('frontier_lifecycle', {}),
                                                'partition': BLOCK, ab.FLAG: arm == 'on'})
        lock_value(ROOT/f'{arm}.json', cfg)
        args = ab.run.parser().parse_args(['--detector-backend','ascent','--segmentation',
            '--detector-url',f'http://127.0.0.1:{PORTS[0]}','--policy-config',str(ROOT/f'{arm}.json'),
            '--clustering-block',BLOCK,'--agent','rpt','--perception','service','--seed','17'])
        require(args.clustering_block == BLOCK and args.perception == 'service', 'Invalid service flags')
    a, b = [read(ROOT/f'{arm}.json') for arm in ARMS]
    require(a['frontier_lifecycle'].pop(ab.FLAG) is False and b['frontier_lifecycle'].pop(ab.FLAG) is True and a == b,
            'Invalid treatment isolation')
    plan = dict(targets=targets, scenes=dict(counts), source=ab.source_fingerprint(REPO/'sparx_agency'),
                release=release_lock(ds,ids), vlm_manifest=rt.manifest_sha256(MODEL),
                revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=REPO, text=True).strip(),
                ascent_runtime=native,
                mask_sha256=hashlib.sha256((root/'pretrained_weights/mobile_sam.pt').read_bytes()).hexdigest(),
                model=MODEL, clustering=BLOCK, preset=preset, seed=17, chunk=CHUNK, split='val')
    if inspect_only:
        return plan
    if (ROOT/BOUNDARY).is_file():
        plan = attach_transition(REPO,ROOT,plan)
        lock_value(ROOT/'experiment-resumed.json',plan)
    else:
        lock_value(ROOT/'experiment.json',plan)
    print(f'Validated {COUNT} paired starts, {len(counts)} scenes, {len(plan_shards(counts, CHUNK))} shards/arm.', flush=True)
    return plan


def environment():
    # Use the same service settings as --preset ascent. Passing a custom policy
    # instead of --preset avoids the launcher replacing the pruning override.
    env = rt.environment(REPO, MODEL, ROOT/'unused')
    for key in ('LLM_ANSWERS_RECORD','LLM_ANSWERS_REPLAY'):
        env.pop(key, None)
    if 'TORCH_HOME' in os.environ:
        env['TORCH_HOME'] = os.environ['TORCH_HOME']
    env.update(PERCEPTION='service', SEGMENTATION='1', DETECTOR_BACKEND='ascent',
               DETECTOR_HOST='127.0.0.1', DETECTOR_PORT=str(PORTS[0]), MP3D_ACTION_TRACE='1',
               HAB_PY=str(HAB), ASCENT_PY=str(HAB), ASCENT_ROOT=str(checkout()), MODELS=str(rt.MODELS),
               HABITAT_VRAM_MIB=str(WORKER_MIB),
               GPU_PLAN_YOLO='gpu', YOLO_VRAM_MIB=str(DETECT_MIB), GPU_PLAN_HABITAT='gpu', GPU_PLAN_LLM='gpu',
               LLM_NUM_CTX='8192', OLLAMA_CONTEXT_LENGTH='8192', LLM_NUM_GPU='', LLM_VRAM_MIB='0',
               OBJNAV_DURABLE_RECORDINGS='1', PYTHONHASHSEED='17', NO_PROXY='localhost,127.0.0.1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    return env


def capacity(total, free, ram, cores, cap):
    # VLM is already resident. Keep headroom for detector inference and the desktop.
    vram = free - DETECT_MIB - max(2048, int(total*(1-rt.CAP)))
    return max(0, min(cap, cores-2, int((ram-8192)//6144), int(vram//WORKER_MIB)))


def warm(env):
    # The generic warm_admission helper checks 4096-token models, not this 8192 preset.
    probe = [str(HAB), '-m', rt.__name__, '--image-probe','3']
    subprocess.run(probe, cwd=REPO, env=env, check=True, timeout=360)
    model_id = rt.tag_digest(MODEL)
    models = rt.api('/api/ps')['models']
    require(len(models) == 1 and models[0]['digest'] == model_id and
            models[0]['size_vram'] == models[0]['size'] > 0 and
            models[0]['context_length'] in (8192,8192*rt.slots(MODEL)), 'VLM did not load fully on GPU with 8192 context')
    lock_value(ROOT/'model.json', {'name':MODEL,'digest':model_id})
    return model_id


def launch(arm, env, maximum):
    dest = ROOT/arm
    rt.require_idle_ports(PORTS)
    total, _, free = rt.memory()
    used_ram, total_ram = rt.ram_sample()
    jobs = capacity(total, free, total_ram-used_ram, len(os.sched_getaffinity(0)), maximum)
    require(jobs > 0, 'Not enough free RAM/VRAM for a detector and one Habitat worker')
    limit = ROOT/'worker_limit.txt'
    active = min(2, jobs)
    ab.write_atomically(limit, str(active))
    run_env = env.copy()
    if (dest/'gpu_plan.json').exists():
        run_env['GPU_PLAN_REPLAY'] = str(dest/'gpu_plan.json')
    cmd = ['bash',str(MP3D/'run_benchmark.sh'),'--version','v1','--agent','rpt','--perception','service',
           '--detector-backend','ascent','--policy-config',str(ROOT/f'{arm}.json'),'--clustering-block',BLOCK,
           '--jobs',str(jobs),'--jobs-file',str(limit),'--shard-episodes',str(CHUNK),'--stall-minutes','45',
           '--record-log-only','--record-frontier-clusters','--full-records','--allow-shared-gpu','--output',str(dest)]
    if arm=='off' and (ROOT/BOUNDARY).is_file():
        # Only after recover() validates every original journal prefix, config and package delta.
        cmd.extend(['--resume-accepting-changes','source_sha256'])
    print(f'{arm}: starting {active} workers, initial budget {jobs}, max {maximum}. Logs: {dest}', flush=True)
    last_change = time.monotonic()
    recent_util = []
    previous_rate = None
    previous_count = sum(1 for p in dest.glob('*/shard_*/episodes.jsonl') for line in p.open('rb') if line.endswith(b'\n'))
    ceiling = maximum
    retry_raise = 0.0
    with rt.managed(cmd, cwd=REPO, env=run_env) as proc:
        while proc.poll() is None:
            try:
                proc.wait(timeout=20)
                break
            except subprocess.TimeoutExpired:
                pass
            if not (dest/'shard_plan.json').exists():
                continue
            total, used, free = rt.memory()
            ram_used, ram_total = rt.ram_sample()
            ram = ram_total-ram_used
            util = int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu',
                                                '--format=csv,noheader,nounits'], text=True).strip())
            with (ROOT/'resources.csv').open('a') as log:
                print(int(time.time()),arm,active,util,free,int(ram),sep=',',file=log)
            recent_util.append(util)
            recent_util = recent_util[-5:]
            elapsed = time.monotonic()-last_change
            if elapsed < 180 and ram >= 8192 and free >= 2048:
                continue
            count = sum(1 for path in dest.glob('*/shard_*/episodes.jsonl') for line in path.open('rb') if line.endswith(b'\n'))
            rate = (count-previous_count)/elapsed
            previous_count = count
            last_change = time.monotonic()
            if last_change >= retry_raise:
                ceiling = maximum
            new = active
            if ram < 8192 or free < 2048:
                new = max(1,active-1)
                ceiling = new
                retry_raise = last_change+900
            elif previous_rate and rate <= previous_rate and active > 1:
                new = active-1
                ceiling = new
                retry_raise = last_change+900
            elif (ram > 8192+6144 and used+WORKER_MIB < total*rt.CAP and
                  len(recent_util) == 5 and sum(recent_util)/5 < 95 and
                  active < min(ceiling,len(os.sched_getaffinity(0))-2) and rate):
                new += 1
            previous_rate = rate if new > active else None
            with (ROOT/'calibration.csv').open('a') as log:
                print(int(time.time()),arm,active,round(rate*3600,2),free,int(ram),new,sep=',',file=log)
            if new != active:
                active = new
                ab.write_atomically(limit,str(active))
                print(f'{arm}: worker cap {active}, GPU {util}%, free VRAM {free} MiB, available RAM {ram:.0f} MiB',flush=True)
                last_change = time.monotonic()
        require(proc.returncode == 0, f'{arm} interrupted. Inspect {dest}/run.log and rerun to resume.')


def collect(plan, arm, model_id):
    rows, signatures = {}, {}
    for job in plan_shards(plan['scenes'],CHUNK):
        folder = job.directory(ROOT/arm)
        meta = read(folder/'run.json')
        cfg = meta['config']
        ids = cfg['selected_episode_ids']
        expected = shard_plan(ROOT,folder,plan,meta,final=True)
        control = control_lock(ROOT,plan,validate_worker(cfg,expected,arm,model_id),lock_value)
        require(meta['finished_utc'] and meta['n_episodes'] == len(ids) == job.episodes
                and read(folder/'summary.json')['overall']['n_episodes'] == len(ids)
                and cfg['shard_index'] == job.index and cfg['shards'] == job.shards and cfg['scenes']==[job.scene],
                f'Incomplete or misassigned shard: {folder}')
        signatures[job.key] = digest([control,cfg['dataset'],ids])
        seen = []
        for _,r in ab.read_episode_rows(folder/'episodes.jsonl'):
            i = r.episode_id
            require(i not in rows and r.scene_id == job.scene and plan['targets'][i] == r.target_category,
                    f'Duplicate or mismatched episode {i}')
            seen.append(i)
            record = compact(r)
            require('error' not in record, f'Agent error, preserve and investigate: {arm}/{i}')
            rec = recording(folder, i)
            for file in ('steps.jsonl.gz', 'trajectory.csv', 'map_journal.npz', 'evaluation.json', 'trace_summary.json'):
                require((rec/file).stat().st_size > 0, f'Missing diagnostic: {rec}/{file}')
            trace = verify_trace(rec, r)
            p = r.agent_info['policy']
            gaps = p.get('frontier_gaps')
            require((gaps is not None) == (arm=='on'), f'Pruning not applied as configured: {arm}/{i}')
            require(all(v is not None and math.isfinite(v) for v in (r.spl,r.soft_spl,r.distance_to_goal_m,r.path_length_m)),
                    f'Invalid metrics: {i}')
            rows[i] = dict(wall_s=r.wall_s, termination=r.termination, cells_settled=(gaps or {}).get('cells_settled',0),
                           failed_stop=bool(r.stop_called and not r.success),vlm_requests=trace['calls'].get('/api/chat',0),
                           vlm_s=trace['seconds'].get('/api/chat',0),
                           success=r.success,spl=r.spl,soft_spl=r.soft_spl,steps=r.steps,path_m=r.path_length_m,
                           dtg_m=r.distance_to_goal_m,wrong_stop=record['wrong_stop'],calls=p['frontier_search']['calls'],
                           failed_calls=p['exploration_fallback']['stats'].get('frontier_vlm_failures',0),
                           gaps=(gaps or {}).get('gaps',0),probed=(gaps or {}).get('probed',0),
                           start=ab.recorded_start(folder,i,r.scene_id,r.target_category),start_m=r.start_distance_to_goal_m)
        require(seen == ids, f'Journal mismatch: {folder}')
    require(set(rows)==set(plan['targets']) and len(rows)==COUNT, f'Incomplete {arm} arm')
    require(read(ROOT/arm/'campaign_summary.json')['complete'] is True, 'Aggregate split not complete')
    require(sum(r['vlm_requests'] for r in rows.values()) > 0, 'No live VLM transport evidence')
    require(sum(r['calls']-r['failed_calls'] for r in rows.values()) > 0, 'No live frontier responses')
    return rows,signatures


def validate_worker(cfg, plan, arm, model_id):
    """Check actual worker receipts both at admission and at collection."""
    m = cfg['method']
    det = m['detector']['metadata']
    require(cfg['source_sha256'] == plan['source'] and cfg['seed'] == 17 and cfg['starts_validated']
            and cfg['renderer'].startswith('cuda') and not cfg['excluded_unreachable_episode_ids']
            and cfg['recording']['enabled'] and not cfg['recording']['video'] and cfg['recording']['frontier_clusters']
            and cfg['checkpoint_protocol'] == 'artifacts-before-score/v1' and not cfg['lean_records']
            and det['backend'] == 'ascent' and m['detector']['device'] == 'cuda:0'
            and all(det['components'][k]['checkpoint_sha256'] == r.sha256 for k,r in RELEASES.items())
            and m['segmenter']['metadata']['checkpoint_sha256'] == plan['mask_sha256']
            and m['segmenter']['device'] == 'cuda:0' and m['segmentation']['enabled']
            and m['target_closing']['method'] == 'ascent' and 'ascent_closing' in m
            and m['pipeline_variant'] == 'rpt' and not m['ground_truth_semantics'] and not m.get('llm_answers')
            and m['llm_identity']['digest'] == model_id and m['llm']['model'] == MODEL
            and m['llm']['num_ctx'] == 8192 and m['llm']['temperature'] == 0 and m['llm']['seed'] == 17,
            'Runtime receipt mismatch: '+arm)
    for policy in (m, cfg['policy']):
        for lifecycle in (policy['adaptation']['frontier_lifecycle'], policy['frontier_search']['lifecycle']):
            require(lifecycle['partition'] == BLOCK and lifecycle[ab.FLAG] is (arm=='on'), 'Treatment drift')
    return require_control(cfg, plan, arm, ab.FLAG)


def statistics(off,on,ids):
    result = ab.paired(off,on,ids)
    rng = np.random.default_rng(17)
    delta = np.array([on[i]['spl']-off[i]['spl'] for i in ids], dtype=np.float64)
    extreme = 0
    for _ in range(400):
        signs = rng.integers(0,2,size=(250,len(ids)),dtype=np.int8)*2-1
        extreme += int((np.abs((delta*signs).sum(axis=1)) >= abs(delta.sum())-1e-12).sum())
    result['spl_permutation_p'] = (extreme+1)/100001
    return result


def report(plan, off, on):
    require(set(off)==set(on)==set(plan['targets']) and len(off)==COUNT,'Expected all 2195 matched starts')
    errors = {i:[off[i].get('error'),on[i].get('error')] for i in off if 'error' in off[i] or 'error' in on[i]}
    require(not errors, 'Agent errors prevent publication')
    ids = sorted(off)
    require(ids and sum(on[i]['probed'] for i in ids)>0, 'No usable pruning data')
    fields = ['success','spl','soft_spl','steps','path_m','dtg_m','calls','wrong_stop','failed_stop','failed_calls','gaps','probed','cells_settled','wall_s','vlm_requests','vlm_s']
    columns = fields+['termination','error']
    table = io.StringIO()
    writer = csv.writer(table,lineterminator='\n')
    writer.writerow(['episode_id','target',*(a+'_'+k for a in ARMS for k in columns)])
    for i in sorted(off):
        if i not in errors:
            ab.check_pose(off[i]['start'],on[i]['start'])
            require(abs(off[i]['start_m']-on[i]['start_m'])<1e-4,f'Start mismatch: {i}')
        writer.writerow([i,plan['targets'][i],*(arm[i].get(k) for arm in (off,on) for k in columns)])
    stats = statistics(off,on,ids)
    metrics = {}
    lines = ['# MP3D v1 val — ASCENT + CogNav, micro-frontier pruning', '',
             f'{COUNT} starts per arm. {len(ids)} valid pairs. {len(errors)} pairs with agent errors excluded from both sides.',
             'Primary: SPL. Secondary: SR. Rates are percentages; differences are ON minus OFF in percentage points.',
             'Wrong STOP = unsuccessful target-closing STOP; failed STOP includes safety STOPs. STOPs, failed calls, probes, gaps and settled cells are totals. Other costs are means per episode. Calls count frontier attempts; VLM requests include frontier retries, not BLIP-2.',
             '[Detailed audit](audit.md) · [Relative changes](effects.csv) · [Reproduction](reproduction.md)',
             '', '|Metric|OFF|ON|Difference|','|---|---:|---:|---:|']
    for key in fields:
        scale = 100 if key in ('success','spl','soft_spl') else 1
        x,y = [sum(a[i][key] for i in ids)*scale/(1 if key in ('wrong_stop','failed_stop','failed_calls','gaps','probed','cells_settled') else len(ids)) for a in (off,on)]
        metrics[key] = dict(off=x,on=y,delta=y-x)
        lines.append(f'|{key}|{x:.3f}|{y:.3f}|{y-x:+.3f}|')
    lines += ['',f"Successes: {sum(off[i]['success'] for i in ids)} → {sum(on[i]['success'] for i in ids)}. "
              f"Gained {len(stats['to_success'])}, lost {len(stats['to_failure'])}.",
              'Paired bootstrap 95% intervals, 10,000 draws; two-sided tests:']
    for key,test,p in [('spl','paired permutation, 100,000 draws','spl_permutation_p'),('sr','exact McNemar','mcnemar_p')]:
        lo,hi = stats[key+'_ci']
        lines.append(f"- Δ{key.upper()}: {100*stats[key+'_diff']:+.3f} pp [{100*lo:+.3f}, {100*hi:+.3f}], {test} p={stats[p]:.5g}")
    for title,group in [('Scene',lambda i:i.split('/')[0]),('Category',lambda i:plan['targets'][i])]:
        lines += ['',f'|{title}|Pairs|ΔSR (pp)|ΔSPL (pp)|','|---|---:|---:|---:|']
        for name in sorted(set(map(group,ids))):
            subset = [i for i in ids if group(i)==name]
            sr,spl = [100*sum(float(on[i][k])-float(off[i][k]) for i in subset)/len(subset) for k in ('success','spl')]
            lines.append(f'|{name}|{len(subset)}|{sr:+.2f}|{spl:+.2f}|')
    benefit = stats['spl_diff'] >= .01 and stats['spl_permutation_p'] < .05 and stats['spl_ci'][0] > 0
    safe = stats['sr_diff'] >= 0 and metrics['wrong_stop']['delta'] <= 0 and metrics['failed_stop']['delta'] <= 0
    verdict = 'Recommend pruning as the default.' if benefit and safe else 'Keep pruning optional and OFF by default; adoption criteria not met.'
    if not safe or stats['spl_ci'][1] < 0:
        verdict = 'Keep pruning disabled; investigate regressions and modify before reconsideration.'
    if errors or any(metrics['failed_calls'][a] for a in ARMS):
        verdict = 'Inconclusive: keep pruning optional and OFF; inspect failed frontier calls before adoption.'
    lines += ['', '## Recommendation', verdict,
              'Rule: SPL gain ≥1 pp, p<0.05 and positive lower CI, no observed decline in SR or increase in incorrect target or overall failed STOPs. Production settings are unchanged.',
              'Episode-level results conditional on these scenes. Secondary tests are exploratory; unchanged SR is not equivalence.']
    save(ROOT/'comparison.json',dict(metrics=metrics,paired=stats,errors=errors,valid_pairs=len(ids),recommendation=verdict))
    ab.write_atomically(ROOT/'episodes.csv',table.getvalue().rstrip('\n'))
    ab.write_atomically(ROOT/'comparison.md','\n'.join(lines))
    from pruning_evidence import export
    export(ROOT, plan, off, on, ids, metrics, stats)
    print('\n'.join(lines),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ('check','report','status','detach'):
        mode.add_argument('--'+flag,action='store_true')
    parser.add_argument('--jobs',type=int,default=max(1,len(os.sched_getaffinity(0))-2),help='Upper limit, not a forced allocation')
    args = parser.parse_args()
    if args.status:
        print('Report:', ROOT/'comparison.md' if (ROOT/'comparison.md').exists() else 'pending')
        if (ROOT/'launcher.log').is_file():
            print('Log:', ROOT/'launcher.log')
        for arm in ARMS:
            journals = (ROOT/arm).glob('*/shard_*/episodes.jsonl')
            print(arm, sum(1 for path in journals for line in path.open() if line.endswith('\n')), '/', COUNT)
        return
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.detach:
        with (ROOT/'launcher.log').open('a') as log:
            child = subprocess.Popen([sys.executable,'-u',str(SCRIPT),'--jobs',str(args.jobs)], cwd=REPO,
                                     stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(f'PID {child.pid}; log: {ROOT}/launcher.log',flush=True)
        time.sleep(2)
        require(child.poll() in (None,0),'Launch failed; see launcher.log')
        return
    with (ROOT/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.report or (not args.check and (ROOT/'comparison.md').exists()):
            plan = read(ROOT/('experiment-resumed.json' if (ROOT/BOUNDARY).is_file() else 'experiment.json'))
            if (ROOT/BOUNDARY).is_file():
                require(plan['recorder_transition']==read(ROOT/BOUNDARY),'Changed recorder provenance')
            model_id = read(ROOT/'model.json')['digest']
            off,base = collect(plan,'off',model_id)
            on,other = collect(plan,'on',model_id)
        else:
            plan = prepare()
            if args.check:
                return
            recover(ROOT,ARMS,plan)
            env = environment()
            for path in (HAB, rt.BIN):
                require(path.is_file(), f'Missing office dependency: {path}')
            require(shutil.disk_usage(ROOT).free >= 40*2**30,'Free at least 40 GiB for log-only records')
            rt.manifest_sha256(MODEL)
            with (ROOT/'ollama.log').open('a') as log, rt.private_server(REPO,MODEL,env,log):
                model_id = warm(env)
                if not (ROOT/'off.validated.json').exists():
                    launch('off',env,args.jobs)
                off,base = collect(plan,'off',model_id)
                lock_value(ROOT/'off.validated.json',base)
                if not (ROOT/'on.validated.json').exists():
                    launch('on',env,args.jobs)
                on,other = collect(plan,'on',model_id)
                lock_value(ROOT/'on.validated.json',other)
        require(base==other,'Service, dataset or policy changed beyond the pruning switch')
        report(plan,off,on)


if __name__ == '__main__':
    main()

