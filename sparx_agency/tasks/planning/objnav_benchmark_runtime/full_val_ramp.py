"""Optional first-attempt ramp above conservative cold RAM admission. No simulator imports or model calls."""
import csv
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.full_val_records import arm_name
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.workstation_4090 import HOST_HEADROOM_MIB


def decision(rows, current, base, slots, peak, available, group_free, gpu, cpus):
    """Six settled samples at the current concurrency; charge two full additional workers for RAM."""
    total, used, free = gpu
    budget = rt.PROFILE.worker_ram_gib * 1024
    card_limit = int((rt.CAP * total - peak) // rt.PROFILE.renderer_mib)
    maximum = min(4 * slots, cpus - 1, card_limit)
    if current > base and (available < HOST_HEADROOM_MIB or group_free < budget or free < rt.RESERVE):
        return base, 'return to cold admission; low live headroom'
    if current >= maximum or len(rows) < 6 or any(int(r['workers']) != current for r in rows):
        return current, 'waiting for settled workers or at ceiling'
    if available < HOST_HEADROOM_MIB + 2 * budget or group_free < 2 * budget + 4096:
        return current, 'insufficient live RAM for another worker and growth reserve'
    if free - 2 * rt.PROFILE.renderer_mib < rt.RESERVE or used + 2 * rt.PROFILE.renderer_mib > total * rt.CAP:
        return current, 'insufficient live VRAM'
    if any(float(r['cpu_pct']) >= 85 for r in rows) or sum(float(r['gpu_util_pct']) for r in rows) / len(rows) >= 80:
        return current, 'compute saturated'
    return current + 1, 'settled workload: CPU, GPU, host and cgroup headroom for one more renderer'


def sample(root):
    state = root / 'status.json'
    if not state.is_file():
        return True
    s = read(state)
    if s.get('dataset') == 'hm3d' or s.get('phase') in ('complete', 'blocked: integrity'):
        return False
    if s.get('phase') != 'running' or s['dataset'] != 'mp3d' or s['attempt'] != 1 or time.time()-state.stat().st_mtime > 65:
        return True
    name = arm_name('mp3d', s['model'])
    support = root / 'support' / name
    jobs = support / 'jobs'
    utilization = root / name / 'utilization.csv'
    if not utilization.exists() or time.time() - utilization.stat().st_mtime > 45:
        return True
    with utilization.open() as stream:
        rows = list(deque(csv.DictReader(stream), maxlen=6))
    if not rows or any(not r.get('gpu_util_pct') for r in rows):
        return True
    cap = int(jobs.read_text().strip())
    admission = read(support / 'admission-001.json')
    history = support / 'live_admission.json'
    previous = read(history) if history.exists() else {'set_to': admission['jobs'], 'time': 0}
    if cap != previous['set_to'] or time.time()-previous['time'] < 105:
        return True  # Never undo a manual drain or the pool governor's downshift.
    membership = Path(f"/proc/{s['pid']}/cgroup").read_text().split('0::', 1)[1].strip()
    group = Path('/sys/fs/cgroup') / membership.lstrip('/')
    group_free = (int((group / 'memory.max').read_text()) - int((group / 'memory.current').read_text())) / 2**20
    ram_used, ram_total = rt.ram_sample()
    gpu = rt.memory()
    target, reason = decision(rows, cap, admission['jobs'], s['slots'], admission['peak_used_mib'],
                              ram_total - ram_used, group_free, gpu, len(os.sched_getaffinity(0)))
    if target != cap and jobs.read_text().strip() == str(cap):
        entry = dict(time=time.time(), stage=name, previous=cap, set_to=target, reason=reason,
                     available_mib=int(ram_total - ram_used), cgroup_free_mib=int(group_free), used_vram_mib=gpu[1])
        write_atomically(jobs, str(target))
        save(history, entry)
        print(json.dumps(entry), flush=True)
    return True


def main(root):
    while not (root / 'complete.json').exists():
        try:
            if not sample(root):
                break
        except (OSError, ValueError, KeyError) as exc:
            # A PID/CSV/job file changing during a restart is never permission to add a worker.
            print(f'no admission on incomplete sample: {exc}', flush=True)
        time.sleep(20)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
