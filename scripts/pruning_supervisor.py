"""Systemd-owned full MP3D campaign. Only systemd restarts or tears down its cgroup."""
import csv
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.request import urlopen

import run_mp3d_ascent_pruning_4090 as run
from run_mp3d_ascent_pruning_4090 import ROOT, REPO, read, save, require, rt
from pruning_integrity import bundle_hash, checkpoint_counts
from sparx_agency.tasks.planning.objnav_benchmark_runtime.resource_monitor import cpu_times

BRANCH = 'results/mp3d-ascent-cognav-micro-frontier-ab-4390'
DEST = Path('results/mp3d-ascent-cognav-micro-frontier-ab-4390')
ENTRY = Path('docs/progress/entries/062-ascent-pruning.md')
STATE = ROOT/'status.json'
RETRY = ROOT/'recovery.json'
FILES = ('experiment.json','off.json','on.json','model.json','comparison.json','comparison.md','episodes.csv',
         'effects.csv','leave_scene_out.csv','audit.md','failures.csv','sensitivity.svg','costs.json',
         'reproduction.md','off.validated.json','on.validated.json','receipts.json',
         'control.json','breakdown.csv','scenes.svg','runtime.json')
if (ROOT/run.BOUNDARY).is_file():
    FILES += (run.BOUNDARY,'experiment-resumed.json')
DOCS = (ENTRY,Path('docs/progress/ROADMAP.md'),Path('CHANGELOG.md'))


def git(*args):
    return subprocess.check_output(['git',*map(str,args)], cwd=REPO, text=True, timeout=180).strip()


def now():
    return datetime.now(timezone.utc).isoformat()


def journal(event, **details):
    with (ROOT/'events.jsonl').open('a') as f:
        print(json.dumps(dict(details,utc=now(),event=event)),file=f,flush=True)
        os.fsync(f.fileno())
    print(now(),event,details,flush=True)


def publication(commit):
    require(git('branch','--show-current') == BRANCH, 'Unexpected branch')
    require(git('rev-parse','HEAD') == commit, 'Unexpected publication HEAD')
    seal = read(ROOT/'analysis.validated')
    require(git('rev-parse','HEAD^') == seal['revision'], 'Source drift')
    allowed = set(map(str,DOCS)) | {str(DEST/name) for name in FILES}
    require(set(git('diff','--name-only','HEAD^','HEAD').splitlines())==allowed, 'Unexpected publication files')
    require(not git('status','--porcelain','--',DEST) and bundle_hash(REPO/DEST, FILES)==seal['bundle'], 'Publication drift')
    git('push','origin',f'{commit}:refs/heads/{BRANCH}')
    remote = git('ls-remote','--exit-code','origin','refs/heads/'+BRANCH).split()[0]
    require(remote == commit,'Remote commit mismatch')
    save(STATE,dict(stage='published',completed=4390,remaining=0,commit=commit,utc=now()))
    save(ROOT/'published.json',dict(commit=commit,remote=remote,utc=now()))
    journal('published',commit=commit)


def finish(revision):
    """Only publish an allow-listed compact evidence set after independent revalidation."""
    seal = read(ROOT/'analysis.validated')
    require(seal['revision']==revision and seal['bundle']==bundle_hash(ROOT,FILES), 'Analysis artifact drift')
    summary = read(ROOT/'comparison.json')
    require(summary['valid_pairs']==2195 and not summary['errors'], 'Incomplete paired comparison')
    rows = list(csv.DictReader((ROOT/'episodes.csv').open()))
    require(len(rows)==2195 and {r['episode_id'] for r in rows}==set(read(ROOT/'experiment.json')['targets']), 'Bad paired CSV')
    require(read(ROOT/'off.validated.json')==read(ROOT/'on.validated.json'), 'Unequal runtime signatures')
    out = REPO/DEST
    out.mkdir(parents=True,exist_ok=True)
    paths = []
    for name in FILES:
        source = ROOT/name
        require(source.is_file() and not source.is_symlink() and 0 < source.stat().st_size < 25*2**20, name)
        shutil.copyfile(source,out/name)
        paths.append(DEST/name)
    for doc in DOCS:
        text = git('show',f'{revision}:{doc}')+'\n'
        if doc == ENTRY:
            text = text.replace('in-progress','done').replace('- [ ]','- [x]').replace('Pending.',f'Validated 2,195 pairs. See [comparison](../../../{DEST}/comparison.md).')
        elif doc.name == 'ROADMAP.md':
            item = next(x for x in text.splitlines() if '062-ascent-pruning' in x)
            text = text.replace(item+'\n','').replace('## Done\n','## Done\n'+item.replace('[ ]','[x]')+'\n',1)
        else:
            text = text.replace('## [Unreleased]',f'## [Unreleased]\n\n### Added\n- [Full MP3D ASCENT pruning comparison]({DEST}/comparison.md): 2,195 matched starts, unchanged production defaults.',1)
        (REPO/doc).write_text(text)
        paths.append(doc)
    git('add','-f','--',*paths)
    require(set(git('diff','--cached','--name-only').splitlines())==set(map(str,paths)), 'Unexpected staged files')
    git('diff','--cached','--check')
    git('commit','-m','results: archive 2,195 matched MP3D ASCENT pruning pairs','-m','Progress: 062-ascent-pruning','--',*paths)
    publication(git('rev-parse','HEAD'))


def workers():
    active = []
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if (p/'cwd').resolve()!=REPO:
                continue
            argv = (p/'cmdline').read_bytes().decode().split('\0')
            if 'sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.run' not in argv or '--output' not in argv:
                continue
            folder = Path(argv[argv.index('--output')+1]).resolve()
            if ROOT not in folder.parents:
                continue
            hb = folder/'heartbeat.json'
            active.append(dict(pid=int(p.name),folder=str(folder.relative_to(ROOT)),
                               age_s=round(time.time()-hb.stat().st_mtime) if hb.exists() else None))
        except (OSError,ValueError,IndexError):
            continue
    return active


def counts():
    return {a:sum(1 for j in (ROOT/a).glob('*/shard_*/episodes.jsonl') for line in j.open('rb') if line.endswith(b'\n')) for a in run.ARMS}


def sample(previous) -> tuple[dict, tuple]:
    busy,total = cpu_times()
    gpu = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu,memory.used,memory.free,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
    util,used,free,temp = map(int,gpu.split(','))
    ram,total_ram = rt.ram_sample()
    thermal = [int(p.read_text())/1000 for p in Path('/sys/class/hwmon').glob('hwmon*/temp*_input') if (p.parent/'name').read_text().strip() in ('coretemp','k10temp')]
    timings = []
    if (ROOT/'ollama.log').exists():
        with (ROOT/'ollama.log').open('rb') as log:
            log.seek(max(0,log.seek(0,2)-65536))
            for line in log.read().decode(errors='replace').splitlines():
                hit = re.search(r'\|\s*200\s*\|\s*([0-9.]+)(ms|s)\s*\|.*POST.*api/chat',line)
                if hit:
                    timings.append(float(hit[1])*(1000 if hit[2]=='s' else 1))
    return dict(vlm_recent_ms=sum(timings[-50:])/min(len(timings),50) if timings else None,
                cpu_pct=round(100*(busy-previous[0])/max(1,total-previous[1]),1),cpu_c=max(thermal,default=None),
                gpu_pct=util,vram_mib=used,free_vram_mib=free,gpu_c=temp,available_ram_mib=int(total_ram-ram),
                free_disk_gib=round(shutil.disk_usage(ROOT).free/2**30,2)), (busy,total)


def audit(plan, checked):
    for arm in run.ARMS:
        for p in (ROOT/arm).glob('*/shard_*/run.json'):
            stamp = p.stat().st_mtime_ns
            if checked.get(p)==stamp:
                continue
            meta = read(p)
            cfg = meta['config']
            expected = run.shard_plan(ROOT,p.parent,plan,meta)
            control = run.validate_worker(cfg,expected,arm,read(ROOT/'model.json')['digest'])
            run.control_lock(ROOT,plan,control,run.lock_value)
            if not (ROOT/'receipts.json').exists():
                m = cfg['method']
                save(ROOT/'receipts.json',dict(revision=plan['revision'],renderer=cfg['renderer'],runtime=cfg['runtime'],
                     **{k:m[k] for k in ('detector','segmenter','blip2','ram','ascent_runtime','ascent_closing',
                                         'llm_identity','planner','target_closing')}))
            checked[p]=stamp


def check_services():
    services = {}
    for url in (rt.URL+'/api/ps',*[f'http://127.0.0.1:{port}/health' for port in run.PORTS]):
        try:
            with urlopen(url,timeout=10) as response:
                data = json.load(response)
            if url.endswith('/ps'):
                services[url] = any(m['digest']==read(ROOT/'model.json')['digest'] and
                                    m['size_vram']==m['size']>0 and m['context_length'] in (8192,8192*rt.slots(run.MODEL))
                                    for m in data['models'])
            else:
                runtime = read(ROOT/'experiment.json')['ascent_runtime']
                services[url] = (data.get('source') == runtime['source'] and data.get('packages') == runtime['packages']
                                 and data['blip2']['match_head'] == 'itc'
                                 and all(data[k]['device'] == 'cuda:0' for k in ('detector', 'segmenter', 'blip2', 'ram')))
        except (OSError, KeyError, ValueError):
            services[url] = False
    return services


def log_faults(offsets):
    """Ignore old attempts; detect fatal shard failures even if the pool starts another."""
    launcher = ROOT/'launcher.log'
    with launcher.open('rb') as log:
        log.seek(offsets.get(launcher,0))
        output = log.read()
        offsets[launcher] = log.tell()
    failed = re.search(rb'\[pool\] end\s+[^\n]+ exit (-?[1-9][0-9]*) [^\n]*',output)
    if failed:
        raise RuntimeError(failed.group().decode(errors='replace'))
    for arm in run.ARMS:
        for path in (ROOT/arm).glob('*/shard_*.console.log'):
            with path.open('rb') as log:
                log.seek(offsets.get(path,0))
                tail = log.read()
                offsets[path] = log.tell()
            if any(msg in tail for msg in (b'CUDA out of memory', b'Fatal Python error', b'Segmentation fault', b'HarnessError: Recording failed',
                                            b'RuntimeError: uncommitted episode', b'CUDA error:')):
                raise RuntimeError('Worker failure in %s: %s' % (path,tail[-1000:].decode(errors='replace')))


def summarize_runtime():
    samples = [json.loads(line) for line in (ROOT/'samples.jsonl').read_text().splitlines() if line.strip()]
    first = read(ROOT/'started.json')['utc']
    last = samples[-1]['utc']
    save(ROOT/'runtime.json',dict(start_utc=first,last_sample_utc=last,
         elapsed_hours=(datetime.fromisoformat(last)-datetime.fromisoformat(first)).total_seconds()/3600,
         samples=len(samples),peak_workers=max(len(s['workers']) for s in samples),
         peak_gpu_c=max(s['resources']['gpu_c'] for s in samples),
         peak_vram_mib=max(s['resources']['vram_mib'] for s in samples),
         min_available_ram_mib=min(s['resources']['available_ram_mib'] for s in samples),
         interventions=sum('"event": "failure"' in line for line in (ROOT/'events.jsonl').open())))


def execute(revision):
    head = git('rev-parse','HEAD')
    require(git('branch','--show-current')==BRANCH, 'Unexpected branch')
    if head!=revision:
        require(git('rev-parse','HEAD^')==revision and git('log','-1','--format=%s')=='results: archive 2,195 matched MP3D ASCENT pruning pairs', 'Source drift')
        return publication(head)
    require(not git('status','--porcelain','--','scripts','sparx_agency','tests'), 'Implementation changed')
    if (ROOT/'analysis.validated').exists():
        return finish(revision)
    run.rt.manifest_sha256(run.MODEL)
    plan = run.prepare()  # Checks the recursive ASCENT checkout and the original policy and server weights.
    if not (ROOT/'started.json').exists():
        save(ROOT/'started.json',dict(utc=now(),revision=revision))
    retries = read(RETRY) if RETRY.exists() else {}
    command = [str(run.HAB),'-u',str(run.SCRIPT)]
    if retries.get('cap'):
        command += ['--jobs',str(retries['cap'])]
    journal('launch',command=command,revision=revision)
    started = last = time.monotonic()
    next_check = started+1800
    previous = cpu_times()
    initial = n = sum(counts().values())
    checked,cache,first_seen = {},{},{}
    offsets = {p:p.stat().st_size for p in ROOT.glob('*/*/shard_*.console.log')}
    if (ROOT/'launcher.log').is_file():
        offsets[ROOT/'launcher.log']=(ROOT/'launcher.log').stat().st_size
    unhealthy = 0
    with (ROOT/'launcher.log').open('a') as log:
        child = subprocess.Popen(command,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
        while child.poll() is None:
            time.sleep(30)
            info,previous = sample(previous)
            progress = checkpoint_counts(ROOT,run.ARMS,cache)
            done = sum(progress.values())
            active = workers()
            audit(plan,checked)
            log_faults(offsets)
            if done>n:
                last = time.monotonic()
                n=done
            rate = (done-initial)*3600/max(1,time.monotonic()-started)
            services = check_services() if active else {}
            unhealthy = unhealthy+1 if not all(services.values()) else 0
            stage = ('analysis' if done==4390 else 'on' if progress['on'] or (ROOT/'off.validated.json').exists()
                     else 'validate_off' if progress['off']==2195 else 'off' if active else 'preflight/calibration')
            eta = (4390-done)/rate if rate>0 else None
            status = dict(utc=now(),stage=stage,revision=revision,errors=[k for k,v in services.items() if not v],
                          counts=progress,completed=done,remaining=4390-done,workers=active,resources=info,services=services,
                          episodes_per_hour=round(rate,2),eta_hours=round(eta,2) if eta is not None else None,
                          eta_utc=(datetime.now(timezone.utc)+timedelta(hours=eta)).isoformat() if eta is not None else None,
                          receipts_checked=len(checked),recovery=retries)
            save(STATE,status)
            if time.monotonic() >= next_check:
                require(git('rev-parse','HEAD')==revision and run.ab.source_fingerprint(REPO/'sparx_agency')==plan['source'], 'Source drift')
                journal('half_hour',**status)
                next_check = time.monotonic()+1800
            with (ROOT/'samples.jsonl').open('a') as f:
                print(json.dumps(status),file=f)
            if info['free_disk_gib']<12:
                raise ValueError('Low disk: preserve all recordings and stop before exhaustion')
            if info['gpu_c']>=86 or (info['cpu_c'] or 0)>=98 or info['available_ram_mib']<2500 or info['free_vram_mib']<512:
                raise RuntimeError('Hardware pressure: '+str(info))
            for w in active:
                first_seen.setdefault(w['pid'],time.monotonic())
            if unhealthy>=3 or time.monotonic()-last>1800 or any(
                    time.monotonic()-first_seen[w['pid']]>1800 and (w['age_s'] is None or w['age_s']>1800) for w in active):
                raise RuntimeError('Service or worker stalled: '+str(status))
        if child.returncode:
            raise RuntimeError('Launcher exit '+str(child.returncode))
    audit(plan,checked)
    require(counts()==dict(off=2195,on=2195), 'Invalid journal totals')
    summarize_runtime()
    hashes = bundle_hash(ROOT,FILES)
    subprocess.run([str(run.HAB),'-u',str(run.SCRIPT),'--report'],check=True,timeout=1800)
    require(hashes==bundle_hash(ROOT,FILES), 'Analysis artifact drift')
    save(ROOT/'analysis.validated',dict(revision=revision,utc=now(),bundle=hashes))
    save(STATE,dict(stage='publishing',completed=4390,remaining=0,utc=now()))
    finish(revision)


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    lock = (ROOT/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (ROOT/'published.json').exists():
        return 0
    try:
        execute((ROOT/'revision').read_text().strip())
        return 0
    except Exception:
        trace = traceback.format_exc()
        prev = read(RETRY) if RETRY.exists() else {}
        n = sum(counts().values())
        attempts = 1+(prev.get('attempts',0) if prev.get('completed')==n else 0)
        recent = sorted(ROOT.glob('*/*/shard_*.console.log'), key=lambda p:p.stat().st_mtime,reverse=True)
        logs = [ROOT/'launcher.log',*(ROOT/a/'run.log' for a in run.ARMS),*recent[:5]]
        tail = ''
        for path in logs:
            if path.exists():
                with path.open('rb') as f:
                    f.seek(max(0,path.stat().st_size-3000))
                    tail += str(path)+'\n'+f.read().decode(errors='replace')
        cap = prev.get('cap')
        if any(k in (trace+tail).lower() for k in ('out of memory','pressure','oom-kill','cuda error','exit 137')):
            cap = max(1,int((ROOT/'worker_limit.txt').read_text())-1) if (ROOT/'worker_limit.txt').exists() else 1
        retry = dict(completed=n,attempts=attempts,cap=cap,utc=now(),error=trace)
        save(RETRY,retry)
        journal('failure',**retry)
        blocked = attempts>=5 or any(x in trace for x in ('Source drift','Implementation changed','Low disk','Runtime receipt mismatch','Treatment drift','Agent error, preserve','Cannot mix different inputs','Journal mismatch','Duplicate journal','Analysis artifact drift','Publication drift'))
        save(STATE,dict(stage='blocked' if blocked else 'recovering',remaining=4390-n,**retry))
        if blocked:
            (ROOT/'BLOCKED.md').write_text('# MP3D campaign blocked\n\n'+json.dumps(retry,indent=2)+'\n\n'+trace+'\n'+tail+'\nPreserve all journals. Resolve the cause before restarting the unit; do not waive identity checks.\n')
            return 42
        return 1


if __name__=='__main__':
    sys.exit(main())

