"""Run the release on every MP3D v1 val episode, unattended and resumable.

    campaign.py prepare --root R --ascent-root A --dataset D   # preflight, freeze the source
    campaign.py run --root R                                   # run or resume, then report

``run`` keeps one model host and ``--workers`` evaluation processes alive. An
episode is finished once its row is on disk; everything else is run again, so
killing this at any point loses at most the episodes in flight.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_official import journal

PACKAGE = "sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_official"
CHUNK = 25
STALL_S = 1500
ATTEMPTS = 4  # crashes on the same episode before it is scored as a failure
MEMORY_MARKS = ("out of memory", "Floating point exception")  # the driver reports exhaustion as either
PORT_VARIABLES = ("QWEN2_5_PORT", "BLIP2ITM_PORT", "SAM_PORT", "GROUNDING_DINO_PORT", "RAM_PORT", "DFINE_PORT")


def say(message):
    print("%s %s" % (time.strftime("%F %T"), message), flush=True)


def environment(config, threads):
    ascent = Path(config["ascent_root"])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MAGNUM_LOG="quiet", HABITAT_SIM_LOG="quiet",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", CUDA_VISIBLE_DEVICES="0",
               OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), ASCENT_ROOT=str(ascent),
               PYTHONPATH=os.pathsep.join([str(Path(config["root"]) / "source"),
                                           str(ascent / "third_party/GroundingDINO"),
                                           str(ascent / "third_party/MobileSAM")]))
    env.update({name: str(config["port"]) for name in PORT_VARIABLES})
    return env


def stop(process):
    """End a process and everything it started (habitat's forkserver outlives its parent)."""
    if process is None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pass
    process.wait()


class Host:
    def __init__(self, config):
        self.config, self.process, self.lock, self.generation = config, None, threading.Lock(), 0

    def healthy(self):
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % self.config["port"], timeout=60) as response:
                return json.load(response)
        except OSError:
            return None

    def ensure(self):
        with self.lock:
            if self.process is not None and self.process.poll() is None and self.healthy():
                return self.generation
            stop(self.process)
            root = Path(self.config["root"])
            log = root / "logs/host.log"
            say("starting the model host")
            with open(log, "a") as stream:
                offset = stream.tell()
                self.process = subprocess.Popen(
                    [sys.executable, "-u", "-m", PACKAGE + ".host", "--port", str(self.config["port"]),
                     "--seed", str(self.config["seed"])], cwd=self.config["ascent_root"],
                    env=environment(self.config, 8), stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            for _ in range(180):
                time.sleep(5)
                with open(log, errors="replace") as stream:
                    stream.seek(offset)
                    if "serving " in stream.read() and self.healthy():
                        self.generation += 1
                        return self.generation
                if self.process.poll() is not None:
                    break
            stop(self.process)
            raise RuntimeError("The model host did not come up; see %s" % log)


class Campaign:
    def __init__(self, config, episodes):
        self.config, self.episodes = config, episodes
        self.root = Path(config["root"])
        self.host = Host(config)
        self.journals = self.root / "journals"
        self.lock = threading.Lock()
        self.queue, self.errors, self.memory_failures, self.workers = [], [], 0, config["workers"]
        self.crash_file = self.root / "crashes.json"
        self.crashes = json.loads(self.crash_file.read_text()) if self.crash_file.exists() else {}
        for scene, ids in journal.pending(self.journals, episodes).items():
            self.queue += [(scene, ids[i:i + CHUNK]) for i in range(0, len(ids), CHUNK)]

    def evaluate(self, slot, scene, ids):
        """Run one chunk in a fresh process. Return (exit code, this attempt's log)."""
        log = self.root / "logs" / ("%s.log" % scene if self.config["workers"] == 1 else "worker%d.log" % slot)
        rows = self.journals / ("%s.jsonl" % scene)
        command = [sys.executable, "-u", "-m", PACKAGE + ".evaluate", "--scene", scene,
                   "--episodes", ",".join(ids), "--journal", str(rows), "--work", str(self.root / ("work/%d" % slot)),
                   "--seed", str(self.config["seed"]), "--dataset", self.config["dataset"]]
        with open(log, "a") as stream:
            stream.write("=== %s %s %s\n" % (time.strftime("%F %T"), scene, ",".join(ids)))
            stream.flush()
            offset = stream.tell()
            process = subprocess.Popen(command, cwd=self.config["ascent_root"], env=environment(self.config, 4),
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                time.sleep(10)
                if time.time() - log.stat().st_mtime > STALL_S:
                    say("worker %d: no output for %d s, restarting it" % (slot, STALL_S))
                    break
                if self.host.process.poll() is not None:
                    say("worker %d: the model host died" % slot)
                    break
        finally:
            stop(process)
        with open(log, errors="replace") as stream:
            stream.seek(offset)
            return process.returncode, stream.read()

    def account(self, scene, ids, code, output):
        """Requeue what did not finish, and give up on an episode only after repeated crashes of its own."""
        done = journal.finished(self.journals)
        left = [i for i in ids if (scene, i) not in done]
        if not left:
            self.memory_failures = 0
            return
        say("%s: exit %s with %d episodes unfinished; tail:\n%s" % (scene, code, len(left), output[-1500:]))
        if "\nWORKER DONE" in output:
            raise RuntimeError("Worker reported success without recording %s %s" % (scene, left))
        if self.host.process.poll() is not None:
            pass
        elif any(mark in output for mark in MEMORY_MARKS) and self.memory_failures < 12:
            self.memory_failures += 1
            if self.memory_failures >= 4 and self.workers > 1:
                say("repeated GPU memory failures: continuing with one worker")
                self.workers = 1
        else:
            key = "%s/%s" % (scene, left[0])
            self.crashes[key] = self.crashes.get(key, 0) + 1
            journal.write_atomic(self.crash_file, json.dumps(self.crashes, indent=1))
            if self.crashes[key] >= ATTEMPTS:
                say("%s crashed %d times: scored as a failure" % (key, ATTEMPTS))
                with open(self.journals / ("%s.jsonl" % scene), "a") as stream:
                    stream.write(json.dumps({"scene": scene, "episode_id": left[0], "seed": self.config["seed"],
                                             "success": 0.0, "spl": 0.0, "failure_cause": "agent_crash",
                                             "agent_error": output[-3000:]}) + "\n")
                left = left[1:]
            if sum(self.crashes.values()) > 60:
                raise RuntimeError("Too many crashes to be episode faults; see logs/")
        if left:
            self.queue.insert(0, (scene, left))
        time.sleep(30)

    def serve(self, slot):
        try:
            while not self.errors:
                with self.lock:
                    if slot >= self.workers or not self.queue:
                        return
                    scene, ids = self.queue.pop(0)
                self.host.ensure()
                code, output = self.evaluate(slot, scene, ids)
                with self.lock:
                    self.account(scene, ids, code, output)
        except Exception as error:  # surfaced by run(); systemd restarts the campaign
            self.errors.append(error)

    def status(self, started, initial):
        rows = list(journal.finished(self.journals).values())
        total = sum(map(len, self.episodes.values()))
        rate = (len(rows) - initial) / max(time.time() - started, 1)
        status = {"done": len(rows), "total": total, "SR": journal.mean(rows, "success"),
                  "SPL": journal.mean(rows, "spl"), "workers": self.workers,
                  "eta_hours": (total - len(rows)) / rate / 3600 if rate else None,
                  "updated": time.strftime("%F %T"), "host": self.host.healthy()}
        journal.write_atomic(self.root / "status.json", json.dumps(status, indent=1))
        return status

    def run(self):
        started, initial, reported = time.time(), len(journal.finished(self.journals)), 0.0
        say("%d episodes done, %d chunks to run" % (initial, len(self.queue)))
        if self.queue:
            self.host.ensure()
        threads = [threading.Thread(target=self.serve, args=(i,), daemon=True) for i in range(self.workers)]
        for thread in threads:
            thread.start()
            time.sleep(60)  # stagger the simulators' start-up allocations
        while any(t.is_alive() for t in threads):
            time.sleep(30)
            if time.time() - reported > 600:
                status, reported = self.status(started, initial), time.time()
                say("progress %(done)d/%(total)d SR %(SR).4f SPL %(SPL).4f ETA %(eta_hours)s h" % status)
            if self.errors:
                break
        if self.errors:
            raise self.errors[0]
        self.status(started, initial)


def prepare(args):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_official.preflight import preflight

    root, ascent, dataset = args.root.resolve(), args.ascent_root.resolve(), args.dataset.resolve()
    repository = Path(__file__).resolve().parents[6]
    for name in ("journals", "logs", "work"):
        (root / name).mkdir(parents=True, exist_ok=True)
    os.chdir(ascent)
    record, episodes = preflight(ascent, dataset, args.seed)
    record["repository_revision"] = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    shutil.copytree(repository / "sparx_agency", root / "source/sparx_agency",
                    ignore=lambda folder, names: [n for n in names if n == "__pycache__" or (
                        not (Path(folder) / n).is_dir() and Path(n).suffix not in (".py", ".json", ".yaml"))])
    config = {"root": str(root), "ascent_root": str(ascent), "dataset": str(dataset), "seed": args.seed,
              "workers": args.workers, "port": args.port, "repository": str(repository), "branch": args.branch}
    journal.write_atomic(root / "manifest.json", json.dumps(dict(record, config=config, episodes=episodes), indent=1))
    say("prepared %s" % root)


def run(args):
    root = args.root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    lock = open(root / "lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    config, episodes = manifest["config"], manifest["episodes"]
    journal.repair(root / "journals")
    campaign = Campaign(config, episodes)
    try:
        campaign.run()
    finally:
        stop(campaign.host.process)
    left = journal.pending(root / "journals", episodes)
    if left:
        raise RuntimeError("Stopped with %d episodes unfinished" % sum(map(len, left.values())))
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_official import report

    report.report(root)
    if args.publish:
        report.publish(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("prepare")
    one.add_argument("--root", type=Path, required=True)
    one.add_argument("--ascent-root", type=Path, required=True)
    one.add_argument("--dataset", type=Path, required=True)
    one.add_argument("--seed", type=int, default=17)
    one.add_argument("--workers", type=int, default=2)
    one.add_argument("--port", type=int, default=13391)
    one.add_argument("--branch", default="integration/objectnav-nadav")
    two = commands.add_parser("run")
    two.add_argument("--root", type=Path, required=True)
    two.add_argument("--publish", action="store_true", help="commit and push the results when complete")
    args = parser.parse_args()
    prepare(args) if args.command == "prepare" else run(args)


if __name__ == "__main__":
    main()
