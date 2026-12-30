"""MP3D hard-400 campaign. --detach starts/resumes; --status reads durable progress; --stop releases the GPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import signal
import subprocess
import time

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_metrics import analyze, canonical_config, publish
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_plan import ARMS, DEFAULT_ROOT, MODELS, check, folder, key, prepare
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ram_gate import mem_available_bytes
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.shard_pool import PoolJob, VramGate, run_pool
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, repair_tails, save

MODULE='sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d'
HOURS=48


class LeaseExpired(Exception):
    pass


class WorkerGate(VramGate):
    def ready(self):
        if mem_available_bytes() < (6 + rt.PROFILE.worker_ram_gib)*1024**3:
            self.last_reason='waiting for renderer RAM and host reserve'
            return False
        return super().ready()


def unit(root):
    return 'mp3d-hard400-'+hashlib.sha256(str(root).encode()).hexdigest()[:10]+'.service'


def progress(root):
    table={}
    for tag in MODELS:
        for arm in ARMS:
            count=errors=0
            for path in (root/'arms'/key(tag)/arm).glob('*/shard_*/progress.json'):
                r=read(path); count+=r['done']; errors+=r['overall'].get('agent_errors',0)
            table[f'{tag}/{arm}']=dict(episodes=count,agent_errors=errors)
    return table


def state(root, phase, **extra):
    counts=progress(root); done=sum(v['episodes'] for v in counts.values())
    lease=read(root/'lease.json'); elapsed=max(0., time.time()-lease['start'])
    save(root/'status.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),phase=phase,completed=done,planned=3200,
          arms=counts,hours_elapsed=elapsed/3600,deadline_utc=time.strftime('%FT%TZ',time.gmtime(lease['until'])),
          linear_eta_hours=(elapsed*(3200-done)/done/3600 if done else None),**extra))
    if any(v['agent_errors'] for v in counts.values()):
        raise ValueError('recorded agent error; not advancing the study or deleting the row')


def child_job(root, tag, arm, spec):
    src=root/('src-'+arm); out=folder(root,tag,arm,spec); home=Path.home()/'datasets'
    argv=[str(rt.HAB),'-m',MODULE+'.run','--episodes-dir',str(home/'objectnav/mp3d/v1/val'),'--scenes-dir',str(home/'scene_datasets'),
          '--scenes',spec['scene'],'--output',str(out),'--episode-ids',*spec['ids'],'--agent','rpt','--perception','ground-truth',
          '--validate-starts','--record-log-only','--allow-shared-gpu','--seed','17']
    if arm!='baseline': argv+=['--policy-config',str(root/'gain008.json')]
    if (out/'run.json').is_file(): argv.append('--resume')
    return PoolJob(f"{arm}/{spec['scene']}/{spec['shard']}",argv,out.parent/(out.name+'.log'),{'OBJNAV_REPO':str(src)},out)


def verified(out, tag, arm, spec, manifest, digest):
    if not (out/'summary.json').is_file(): return False
    canonical_config(read(out/'run.json'),tag,arm,spec,manifest,digest)
    with (out/'episodes.jsonl').open() as f:
        rows=[json.loads(line) for line in f]
    if [r['episode_id'] for r in rows]!=spec['ids'] or any(r['agent_error'] or r['target_category']!=manifest['targets'][r['episode_id']] for r in rows):
        raise ValueError(f'completed shard has missing, foreign, or failed rows: {out}')
    return True


def process_stage(root, manifest, wave, tag, executor, futures, deadline):
    stage=root/'support'/key(tag); stage.mkdir(exist_ok=True,parents=True)
    specs=[s for s in manifest['shards'] if s['wave']==wave]
    tag_file=stage/'identity.json'; prior=read(tag_file)['digest'] if tag_file.exists() else None
    jobs=[]; work={}
    def audit(arm,s):
        future=executor.submit(analyze,root,tag,arm,s,manifest,read(tag_file)['digest']); futures.append(future)
    def reap():
        for f in list(futures):
            if f.done(): f.result(); futures.remove(f)
    for j,s in enumerate(specs):
        for arm in (ARMS if j%2==0 else ARMS[::-1]):
            out=folder(root,tag,arm,s)
            if (out/'summary.json').is_file():
                if not prior: raise ValueError(f'unowned shard: {out}')
                verified(out,tag,arm,s,manifest,prior); audit(arm,s); continue
            job=child_job(root,tag,arm,s); jobs.append(job); work[job.key]=(arm,s)
    if not jobs: return
    if time.time()>=deadline: raise LeaseExpired()
    if rt.manifest_sha256(tag)!=manifest['model_manifests'][tag]: raise ValueError('local model manifest changed')
    src=root/'src-gain008'; env=rt.environment(src,tag,root/'unused'); env.pop('LLM_ANSWERS_RECORD'); env['PYTHONDONTWRITEBYTECODE']='1'
    state(root,'GPU preflight',model=tag,wave=wave)
    with (stage/'ollama.log').open('ab',buffering=0) as log, rt.private_server(src,tag,env,log) as server:
        digest=rt.tag_digest(tag)
        if prior and prior!=digest: raise ValueError(f'served model changed: {tag}')
        save(tag_file,dict(model=tag,digest=digest)); probe=rt.warm_admission(src,tag,digest,env)
        save(stage/(wave+'-admission.json'),probe); ceiling=probe['admitted_jobs']
        # run_pool normally overlays the shell environment. Use ONLY the pinned child environment,
        # and cwd=the detached worker tree (otherwise Python -m could import the wrong policy).
        def popen(cmd, *, env: dict, **kw):
            child_src=Path(env['OBJNAV_REPO']); clean=rt.environment(child_src,tag,root/'unused'); clean.pop('LLM_ANSWERS_RECORD')
            return subprocess.Popen(cmd,cwd=child_src,env=clean,**kw)
        def cap():
            if time.time()>=deadline: raise LeaseExpired()
            if server.poll() is not None: raise RuntimeError('private VLM server exited')
            if shutil.disk_usage(root).free < 12*1024**3: raise OSError('less than 12 GiB free; preserving completed rows')
            reap()
            return ceiling if mem_available_bytes() > 8*1024**3 else 1
        def beat(running,pending):
            state(root,'running',model=tag,wave=wave,workers=running,queued_shards=pending,worker_ceiling=ceiling)
            publish(root,manifest)
        def ended(job,code):
            arm,s=work[job.key]
            if code: raise RuntimeError(f'{job.key} exited {code}; see {job.log_path}')
            if not verified(job.directory,tag,arm,s,manifest,digest): raise ValueError('worker exited without summary')
            audit(arm,s)
        codes,left=run_pool(jobs,cap=cap,gate=WorkerGate(rt.PROFILE.renderer_mib,rt.CAP),popen=popen,on_exit=ended,
                            heartbeat=beat,heartbeat_s=45,stall_s=1800,log=lambda msg: print(msg,flush=True))
        if left or any(codes.values()): raise RuntimeError(f'incomplete wave {wave}/{tag}')
    reap()


def supervise(root):
    with (root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=read(root/'experiment.json'); check(root,manifest)
        lease=root/'lease.json'
        if not lease.is_file():
            start=time.time(); save(lease,dict(start=start,until=start+HOURS*3600))
        deadline=read(lease)['until']
        if (root/'metrics.json').exists() and read(root/'metrics.json').get('complete'):
            publish(root,manifest,final=True); state(root,'complete'); return
        if time.time()>=deadline: state(root,'paused: compute window ended'); return
        signal.signal(signal.SIGTERM,signal.default_int_handler)
        futures=[]
        try:
            with ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn')) as executor:
                for wave in ('canary','quarter1','quarter2','quarter3','quarter4'):
                    for tag in MODELS:
                        for attempt in range(3):
                            for arm in ARMS: repair_tails(root/'arms'/key(tag)/arm)
                            try:
                                process_stage(root,manifest,wave,tag,executor,futures,deadline); break
                            except (OSError,RuntimeError,subprocess.TimeoutExpired) as e:
                                if attempt==2: raise
                                state(root,'retrying',wave=wave,model=tag,error=str(e)); time.sleep(30*(attempt+1))
                state(root,'finishing offline audits')
                for future in futures: future.result()
            publish(root,manifest,final=True); state(root,'complete')
        except (LeaseExpired,KeyboardInterrupt) as e:
            publish(root,manifest); state(root,'paused: compute window ended' if isinstance(e,LeaseExpired) else 'stopped')
        except Exception as e:
            state(root,'failed',error=repr(e)); raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    modes=p.add_mutually_exclusive_group()
    for x in ('detach','status','stop','work'): modes.add_argument('--'+x,action='store_true')
    args=p.parse_args(argv); root=args.root.expanduser().resolve(); name=unit(root)
    if args.status:
        print((root/'status.json').read_text() if (root/'status.json').exists() else 'not started'); return
    if args.stop:
        subprocess.run(['systemctl','--user','stop',name],check=True); return
    if args.work: supervise(root); return
    if not args.detach: p.error('supply --detach, --status, or --stop')
    if subprocess.run(['systemctl','--user','is-active','--quiet',name]).returncode==0:
        print(f'already running: {name}'); return
    manifest=prepare(root)
    if (root/'metrics.json').exists() and read(root/'metrics.json').get('complete'):
        publish(root,manifest,final=True); print(f'already complete: {root}/comparison.md'); return
    publish(root,manifest)
    subprocess.run(['systemd-run','--user','--collect','--unit',name,'--working-directory',str(root/'controller'),
        '-p','Type=exec','-p','KillMode=mixed','-p','TimeoutStopSec=180','-p','Restart=on-abnormal','-p','RestartSec=45',
        '-p',f'StandardOutput=append:{root}/orchestrator.log','-p','StandardError=inherit',
        '--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MAGNUM_LOG=quiet','--setenv=HABITAT_SIM_LOG=quiet',
        str(rt.HAB),'-u','-m',MODULE+'.hard400_run','--work','--root',str(root)],check=True)
    print(f'{name}; progress: {root}/status.json; paired table: {root}/comparison.md')


if __name__=='__main__': main()
