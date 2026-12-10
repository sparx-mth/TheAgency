"""One fresh native ASCENT rematch. Run from a dedicated worktree; never manage another run's processes."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from sparx_agency.core.common.file_digest import sha256_of
from sparx_agency.core.mapping.detection.ascent_releases import RELEASES
from sparx_agency.core.mapping.detection.ascent_vocabulary import CAPTION, COCO, COCO_SCORE, GOALS, LABELS, OPEN_SCORE, STAIR_SCORE
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair import REPO, build_plan, command, launch_receipts, require_idle_reference
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import arm_scores, digest, read, require, save, write_ids
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_loss698_publish import BUNDLE, CODE, publish, receipts
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_loss698_results import final_results, freeze_snapshot, publish_progress
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ram_gate import mem_available_bytes
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import source_fingerprint
from sparx_agency.tasks.planning.objnav_benchmark_runtime.workstation_4090 import require_idle_ports

BRANCH = 'exp/mp3d-ascent-fixed698'
BASE = '3a2801f674df3ba7e2dd3ecc48a1a95b2c5c2a73'
ROOT = REPO/'runs/ascent-fixed698'
RESULT = rt.MP3D/'results/mp3d_ascent_fixed698'
PRIVATE_PORTS = (11471, 18293, 18296)  # local Ollama, native detector, CPU MobileSAM (never the reference endpoints)
POLL = 45


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO, text=True).strip()


def inputs(cohort):
    prov = read(cohort/'provenance.json')
    reference = Path(prov['old_run']).parent
    native = cohort.parent/'native_cbed01f9'
    plan = build_plan(cohort, REPO, 'cohort')
    require(len(plan['ids']) == len(set(plan['ids'])) == 698 and all(not plan['original'][i]['success'] for i in plan['ids']),
            'not the original GT-win/detector-loss selection')
    require(plan['protocol']['max_steps'] == 500 and plan['protocol']['success_distance_m'] == .1 and
            plan['protocol']['distance_to'] == 'view_points' and plan['protocol']['require_stop_for_success'], 'wrong protocol')
    rec = read(native/'detection_server-identity.json')['metadata']['preprocessing']
    require(rec['caption'] == CAPTION+' stair .' and rec['goal_names'] == GOALS and rec['closed_prompts'] == list(COCO)
            and rec['open_prompts'] == [*LABELS,'stair'] and rec['stair_threshold'] == STAIR_SCORE, 'ASCENT vocabulary drift')
    for r in RELEASES.values():
        path = r.verify_checkpoint(rt.MODELS/'native-vision'/r.filename)
        r.verify_checkout(path.parent)
    require(sha256_of(rt.MODELS/'mobile_sam.pt') == plan['mask_sha256'], 'wrong MobileSAM bytes')
    require(rt.manifest_sha256(plan['model']) == read(reference/'experiment.json')['manifest_sha256'], 'wrong local VLM')
    plan.update(base=BASE, native=str(native), endpoints=[f'http://127.0.0.1:{p}' for p in PRIVATE_PORTS],
                weight_paths=[str(rt.MODELS/'native-vision'/RELEASES[k].filename) for k in ('dfine', 'grounding_dino')],
                detector_receipt=dict(caption=rec['caption'], categories=GOALS,
                closed_prompts=rec['closed_prompts'], open_prompts=rec['open_prompts'],
                gates=[COCO_SCORE,OPEN_SCORE,STAIR_SCORE], weights={k:r.receipt() for k,r in RELEASES.items()}),
                invocation=str(reference/'support/ascent/attempt-0001/invocation.json'))
    return plan


def environment(plan):
    # This pinned inference profile contains no credentials. Override all writable paths/endpoints.
    original = read(Path(plan['invocation']))['env']
    llm, detector, segmenter = PRIVATE_PORTS
    env = dict(original, OBJNAV_REPO=str(REPO), PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE='1',
               GIT_OPTIONAL_LOCKS='0', MODELS=str(rt.MODELS), NO_PROXY='localhost,127.0.0.1',
               OLLAMA_HOST=f'127.0.0.1:{llm}', LLM_BASE_URL=f'http://127.0.0.1:{llm}', OLLAMA_MODE='external',
               OLLAMA_NOPRUNE='1', OLLAMA_NO_CLOUD='1', DETECTOR_HOST='127.0.0.1', DETECTOR_PORT=str(detector),
               SEGMENTER_PORT=str(segmenter), SEGMENTER_DEVICE='cpu', DFINE_MODEL=str(rt.MODELS/'native-vision'/RELEASES['dfine'].filename),
               OPEN_MODEL=str(rt.MODELS/'native-vision'/RELEASES['grounding_dino'].filename),
               SAM_WEIGHTS=str(rt.MODELS/'mobile_sam.pt'), OBJNAV_DURABLE_RECORDINGS='1', TMPDIR=str(ROOT/'tmp'),
               XDG_CACHE_HOME=str(ROOT/'cache'), HF_HOME=str(ROOT/'cache/hf'), TORCH_HOME=str(ROOT/'cache/torch'),
               CUDA_CACHE_PATH=str(ROOT/'cache/cuda'), YOLO_CONFIG_DIR=str(ROOT/'cache/ultralytics'),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', LLM_NUM_GPU='', LLM_VRAM_MIB='9500',
               HABITAT_RENDERERS='4', DETECT_PY=str(Path.home()/'.venvs/objnav-detector/bin/python'))
    require(env['PERCEPTION'] == 'service' and env['SEED'] == env['LLM_SEED'] == '17' and
            env['LLM_MODEL'] == plan['model'] and env['LLM_NUM_CTX'] == env['OLLAMA_CONTEXT_LENGTH'] == '8192' and
            not env.get('LLM_ANSWERS_REPLAY') and not env.get('LLM_ANSWERS_RECORD'), 'wrong historical method environment')
    return env


def prepare(cohort, snapshot):
    require(git('branch','--show-current') == BRANCH and git('rev-parse','HEAD') == BASE, 'wrong run worktree or revision')
    plan = inputs(cohort.resolve())
    cut = freeze_snapshot(Path(plan['native']), snapshot.resolve(), plan)
    plan.update(snapshot_digest=digest(cut), environment_digest=digest(environment(plan)), code_receipts=receipts(REPO, CODE))
    ROOT.mkdir(parents=True, exist_ok=False)  # From zero: do not copy, resume or mix any prior episode scores.
    (ROOT/'tmp').mkdir()
    (ROOT/'service-home').mkdir()
    for subdir in ('hf','torch','cuda','ultralytics'):
        (ROOT/'cache'/subdir).mkdir(parents=True)
    save(ROOT/'trial.json', plan); save(ROOT/'episode_ids.json', plan['ids']); save(ROOT/'weights_only_snapshot.json', cut)
    save(ROOT/'command.json', command(ROOT, REPO, 'ascent', jobs=4) + ['--full-records'])
    write_ids(ROOT/'original_failed_698_ids.txt', plan['ids'])
    publish_progress(ROOT, plan, {}, 'prepared')


def idle_reason(plan):
    try:
        require_idle_reference(Path(plan['native_lock']))
    except ValueError:
        return 'weights-only reference still holds its run lock'
    # A supervisor can restart. Do not steal its card in the restart interval.
    n = read(Path(plan['native'])/'status.json')
    if n.get('phase') not in ('complete','complete_with_errors') or n.get('scored') != len(plan['ids']):
        return 'waiting for weights-only reference to finish'
    pids = subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                                   text=True, timeout=10).strip()
    if pids:
        return 'GPU has active compute clients'
    util, used = map(int, subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu,memory.used',
                   '--format=csv,noheader,nounits'], text=True, timeout=10).strip().split(','))
    if util > 10 or used > 2048:
        return f'GPU not idle ({util}%, {used} MiB)'
    if mem_available_bytes() < 36*2**30 or shutil.disk_usage(ROOT).free < 30*2**30:
        return 'insufficient free RAM or disk for four workers'
    try:
        require_idle_ports(PRIVATE_PORTS)
    except ValueError as exc:
        return str(exc)
    return None


def wait_idle(plan):
    idle = 0
    while True:
        reason = idle_reason(plan)
        idle = 0 if reason else idle+1
        if idle >= 2:
            return
        publish_progress(ROOT, plan, {}, 'waiting_for_resources', reason=reason or 'confirming sustained idle')
        time.sleep(POLL)


def foreign_compute():
    own = Path('/proc/self/cgroup').read_text()
    pids = subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                                   text=True, timeout=10).split()
    for pid in pids:
        try:
            if not pid.isdecimal() or (Path('/proc')/pid/'cgroup').read_text() != own:
                return True
        except FileNotFoundError:
            continue  # process exited between the driver snapshot and /proc
        except PermissionError:
            return True
    return False


def run(plan):
    require(git('branch','--show-current') == BRANCH and git('rev-parse','HEAD') == BASE, 'worktree moved')
    require(not (ROOT/'ascent').exists(), 'fresh-run entry point refuses pre-existing treatment scores')
    wait_idle(plan)
    require(source_fingerprint(REPO/'sparx_agency') == plan['source_sha256'] and launch_receipts(REPO) == plan['launch_receipts']
            and read(ROOT/'episode_ids.json') == plan['ids'], 'frozen source/inputs changed while waiting')
    env = environment(plan)
    require(digest(env) == plan['environment_digest'], 'inference environment drift')
    require((Path.home()/'datasets/objectnav/mp3d/v1/val/val.json.gz').is_file(), 'missing dataset; no download allowed')
    require_idle_ports(PRIVATE_PORTS)
    publish_progress(ROOT, plan, {}, 'starting_private_services')
    server_env = dict(env, HOME=str(ROOT/'service-home'))
    with (ROOT/'ollama.log').open('ab') as log, rt.private_server(REPO, plan['model'], server_env, log, port=PRIVATE_PORTS[0]) as vlm:
        require(rt.tag_digest(plan['model'], port=PRIVATE_PORTS[0]) == plan['model_digest'], 'private VLM digest mismatch')
        argv = command(ROOT, REPO, 'ascent', jobs=4) + ['--full-records']
        require(argv == read(ROOT/'command.json'), 'launch differs from frozen command')
        with rt.managed(argv, cwd=REPO, env=env) as launcher:
            while launcher.poll() is None:
                require(vlm.poll() is None and shutil.disk_usage(ROOT).free > 12*2**30, 'private VLM lost or low disk')
                require(not foreign_compute(), 'another GPU workload appeared; yielding this unit only')
                rows = arm_scores(ROOT, plan, 'ascent', {})
                publish_progress(ROOT, plan, rows, 'running')
                try:
                    launcher.wait(timeout=POLL)
                except subprocess.TimeoutExpired:
                    pass
            require(launcher.returncode == 0, f'ASCENT launcher exit {launcher.returncode}; see run.log and scene logs')
    summary, rows = final_results(ROOT, REPO/RESULT, plan)
    bundle = receipts(REPO, [str(RESULT/n) for n in BUNDLE])
    publish_progress(ROOT, plan, rows, 'validated', result=str(RESULT), bundle_receipts=bundle)
    print(summary['corrected'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest='operation', required=True)
    prep = modes.add_parser('prepare'); prep.add_argument('--cohort', type=Path, required=True)
    prep.add_argument('--snapshot', type=Path, required=True)
    execute = modes.add_parser('run-when-idle')
    execute.add_argument('--commit-push', action='store_true', help='publish only after 698 validated episodes')
    a = p.parse_args()
    if a.operation == 'prepare':
        prepare(a.cohort,a.snapshot); return
    plan = read(ROOT/'trial.json')
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(plan)
        except BaseException as exc:
            # Do not let a reporting or startup error hide the original exception.
            status = read(ROOT/'status.json')
            try:
                publish_progress(ROOT, plan, arm_scores(ROOT, plan, 'ascent', {}), 'interrupted', error=repr(exc))
            except Exception as report_error:
                save(ROOT/'status.json', dict(status, phase='interrupted', last_good_phase=status['phase'],
                                              error=repr(exc), reporter_error=repr(report_error)))
            raise
        if a.commit_push:
            try:
                publish(REPO, ROOT, RESULT, BRANCH, BASE)
            except Exception as exc:
                status = read(ROOT/'status.json')
                if status['phase'] != 'push_failed':
                    save(ROOT/'status.json', dict(status, phase='publication_failed', error=repr(exc)))
                raise


if __name__ == '__main__':
    main()
