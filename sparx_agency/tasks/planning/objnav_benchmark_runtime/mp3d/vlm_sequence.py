"""Run or resume the three full MP3D GT frontier VLM arms in order. See run_vlm_sequence.sh."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from sparx_agency.tasks.planning.objnav_benchmark.results_io import utc_now, write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_records as records
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as runtime

REPO = Path(__file__).resolve().parents[5]
DEFAULT_ROOT = REPO / "runs/mp3d_v1_val_gt_vlm_sequence"
MODULE = "sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d"
ATTEMPTS = 3


def note(text):
    print(f"[{utc_now('%FT%TZ')}] {text}", flush=True)


def state(root, phase, tag=None, **more):
    records.save(root / "status.json", dict(utc=utc_now("%FT%TZ"), pid=os.getpid(), phase=phase, model=tag, **more))


def unit(root):
    suffix = uuid.uuid5(uuid.NAMESPACE_URL, root.as_uri()).hex[:10]
    return f"mp3d-vlm-sequence-{suffix}.service"


def detach(root):
    root.mkdir(parents=True, exist_ok=True)
    name = unit(root)
    if subprocess.run(["systemctl", "--user", "is-active", "--quiet", name]).returncode == 0:
        note(f"already running: {name}")
        return
    log = root / "orchestrator.log"
    # A transient *service*, not a scope in the IDE session. Mixed kill mode cleans up even a
    # shard in its own session after an abnormal supervisor death, before systemd restarts it.
    subprocess.run(["systemd-run", "--user", "--collect", "--unit", name, "--working-directory", str(REPO),
                    "-p", "Type=exec", "-p", "KillMode=mixed", "-p", "TimeoutStopSec=180", "-p", "Restart=on-abnormal",
                    "-p", "RestartSec=45", "-p", f"StandardOutput=append:{log}", "-p", "StandardError=inherit",
                    str(runtime.HAB), "-u", "-m", MODULE + ".vlm_sequence", "--root", str(root)], check=True)
    note(f"detached: {name}; log: {log}")


def status(root):
    print(f"{unit(root)}: ", end="", flush=True)
    subprocess.run(["systemctl", "--user", "is-active", unit(root)])
    if (root / "status.json").exists():
        print((root / "status.json").read_text().strip())
    for tag in runtime.TAGS:
        out = records.stage_dir(root, tag)
        done, errors = records.progress(out)
        print(f"{tag:26} {done:4}/{records.TOTAL} episodes | {errors} agent errors | {out.name}")
    print(f"log: {root / 'orchestrator.log'}")


def watch(root, out, tag, proc, server, governor, jobs, attempt):
    last_done, last_change = -1, time.monotonic()
    while True:
        try:
            return proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        if server.poll() is not None or governor.poll() is not None:
            raise RuntimeError("private server or worker governor exited during the campaign")
        done, errors = records.progress(out)
        if errors:
            raise ValueError(f"{errors} scored agent errors in {out}: stopping before later arms; inspect shard logs")
        if done != last_done:
            note(f"{tag}: {done}/{records.TOTAL} episodes")
            last_done, last_change = done, time.monotonic()
        elif time.monotonic() - last_change > 3600:
            raise RuntimeError(f"{tag}: no episode completed for an hour; see {out / 'run.log'}")
        state(root, "running", tag, done=done, attempt=attempt, jobs_ceiling=jobs, launcher_pid=proc.pid)


def launch(root, src, out, tag, answers, support, attempt):
    ref = records.read(src / records.REFERENCE / "run.json")["config"]
    env = runtime.environment(src, tag, answers)
    state(root, "GPU preflight", tag, attempt=attempt)
    with (support / "ollama.log").open("ab", buffering=0) as ollog, runtime.private_server(src, tag, env, ollog) as server:
        digest = runtime.tag_digest(tag)
        identity = out / "served-digest.txt"
        if identity.exists() and identity.read_text().strip() != digest:
            raise ValueError(f"{tag} now serves a different immutable revision; refusing resume")
        write_atomically(identity, digest)
        probe = runtime.warm_admission(src, tag, digest, env)
        records.save(support / "gpu_probe.json", probe)
        jobs = probe["admitted_jobs"]
        note(f"{tag}: three-view GPU preflight passed; peak {probe['peak_used_mib']} MiB; "
             f"{probe['slots']} request slot(s), up to {jobs} renderers")
        jobs_file = support / "jobs"
        write_atomically(jobs_file, str(jobs))
        plan = out / "gpu_plan.json"
        env["HABITAT_RENDERERS"] = str(jobs)
        if plan.exists():
            env["GPU_PLAN_REPLAY"] = str(plan)  # freeze device provenance; live jobs may safely decrease
        command = [str(src / runtime.MP3D / "run_benchmark.sh"), "--version", "v1", "--agent", "rpt",
                   "--perception", "ground-truth", "--full-records", "--record-log-only", "--jobs", str(jobs),
                   "--shard-episodes", "20", "--llm-servers", "1", "--stall-minutes", "30", "--output", str(out)]
        with (support / "launcher.log").open("ab", buffering=0) as log:
            opts = dict(cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT)
            with runtime.managed([*command, "--preflight"], **opts) as pre:
                if pre.wait(timeout=600):
                    raise RuntimeError(f"dataset preflight failed; see {log.name}")
            cfg = records.read(out / "preflight.json")["configuration"]
            records.check_config(cfg, ref, tag, digest, answers)
            if (cfg["dataset"]["episode_count"], cfg["dataset"]["scene_count"]) != (records.TOTAL, records.SCENES):
                raise ValueError("preflight is not the full MP3D validation dataset")
            env["GPU_PLAN_REPLAY"] = str(plan)
            records.repair_tails(out)
            gov = [str(runtime.HAB), "-u", "-m", MODULE + ".jobs_governor", "--jobs-file", str(jobs_file),
                   "--ceiling", str(jobs), "--log", str(support / "governor.csv")]
            with runtime.managed(gov, **opts) as governor, runtime.managed([*command, "--jobs-file", str(jobs_file)], **opts) as proc:
                state(root, "running", tag, attempt=attempt, jobs_ceiling=jobs, launcher_pid=proc.pid)
                if watch(root, out, tag, proc, server, governor, jobs, attempt):
                    raise RuntimeError(f"campaign exited {proc.returncode}; see {log.name} and {out / 'run.log'}")
    return digest


def stage(root, src, tag, manifest):
    out = records.stage_dir(root, tag)
    answers = root / "answers" / out.name
    records.own_stage(out, answers, tag, manifest)
    support = root / "support" / out.name
    support.mkdir(parents=True, exist_ok=True)
    reference = src / records.REFERENCE
    if (out / "campaign_summary.json").exists() and records.read(out / "campaign_summary.json").get("complete"):
        # Verify completion again, including row identities, before skipping; never load a completed model.
        row = records.result(out, reference, tag, (out / "served-digest.txt").read_text().strip(), answers)
        if row is not None:
            note(f"already verified: {tag}, all {records.TOTAL} episodes")
            return row
    for attempt in range(1, ATTEMPTS + 1):
        try:
            digest = launch(root, src, out, tag, answers, support, attempt)
            row = records.result(out, reference, tag, digest, answers)
            if row is None:
                raise RuntimeError(f"launcher exited without a complete split: {out}")
            note(f"verified: {tag}, all {records.TOTAL} unique reference episodes")
            return row
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
            if attempt == ATTEMPTS:
                raise
            delay = 60 * attempt
            note(f"{tag}: {exc}; resuming the SAME directory after {delay}s ({attempt}/{ATTEMPTS})")
            state(root, "retry wait", tag, attempt=attempt, error=str(exc))
            time.sleep(delay)


def supervise(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "sequence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tag = None
        try:
            state(root, "initializing")
            src = runtime.snapshot(REPO, root)
            marker = root / "sequence.json"
            manifests = {t: runtime.manifest_sha256(t) for t in runtime.TAGS}
            identity = dict(baseline=runtime.BASE, transport=runtime.TRANSPORT, order=list(runtime.TAGS),
                            manifests=manifests, binary=str(runtime.BIN), store=str(runtime.STORE))
            if marker.exists() and records.read(marker) != identity:
                raise ValueError(f"sequence settings/weights changed: {marker}")
            records.save(marker, identity)
            reference = records.read(src / records.REFERENCE / "campaign_summary.json")
            summary = {"qwen2.5vl:7b": reference["overall"]}
            records.comparison(root, summary)
            for tag in runtime.TAGS:
                note(f"stage {1 + runtime.TAGS.index(tag)}/3: {tag}")
                summary[tag] = stage(root, src, tag, manifests[tag])
                records.comparison(root, summary)
            state(root, "complete", verified_new_episodes=len(runtime.TAGS) * records.TOTAL)
            note(f"all arms verified; {root / 'comparison.md'}")
        except KeyboardInterrupt:
            state(root, "stopped", tag)
            note("stopped; relaunch with --detach to resume")
            raise SystemExit(130)
        except Exception as exc:
            state(root, "failed", tag, error=str(exc))
            note(f"STOPPED at {tag}: {exc}; fix the cause, then --detach to resume")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for key in ("detach", "status", "stop"):
        mode.add_argument("--" + key, action="store_true")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if args.detach:
        detach(root)
    elif args.status:
        status(root)
    elif args.stop:
        subprocess.run(["systemctl", "--user", "stop", unit(root)], check=True)
    else:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        supervise(root)


if __name__ == "__main__":
    main()
