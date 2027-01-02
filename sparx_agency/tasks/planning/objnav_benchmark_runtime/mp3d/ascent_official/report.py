"""Aggregate the journals into the published result, and commit it."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import random
import shutil
import subprocess
import time

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_official import journal

NAME = "mp3d_v1_ascent_official_seed17"
PAPER_SR, PAPER_SPL = 0.445, 0.155  # Gong et al., arXiv 2505.23019 v4, Table VI, MP3D
RUNTIME = Path("sparx_agency/tasks/planning/objnav_benchmark_runtime")
CODE = RUNTIME / "mp3d/ascent_official"
RESULTS = RUNTIME / "mp3d/results" / NAME
ENTRY = Path("docs/progress/entries/069-mp3d-ascent-reproduction.md")
TEST = RUNTIME / "tests/test_ascent_official.py"
COLUMNS = ("scene", "episode_id", "target_object", "success", "spl", "soft_spl", "distance_to_goal", "num_steps",
           "target_detected", "stop_called", "traveled_stairs", "failure_cause", "wall_s", "finished_at")


def interval(values, draws=2000):
    """95% percentile bootstrap of a mean over episodes."""
    generator, n = random.Random(17), len(values)
    means = sorted(sum(generator.choices(values, k=n)) / n for _ in range(draws))
    return means[int(draws * .025)], means[int(draws * .975)]


def table(title, groups):
    lines = ["## %s" % title, "", "| | episodes | SR | SPL |", "|---|---:|---:|---:|"]
    lines += ["| %s | %d | %.1f%% | %.1f%% |" % (k, n, 100 * sr, 100 * spl) for k, (n, sr, spl) in groups.items()]
    return lines + [""]


def summary(rows, manifest, crashes):
    sr, spl = journal.mean(rows, "success"), journal.mean(rows, "spl")
    low, high = interval([r["success"] for r in rows])
    spl_low, spl_high = interval([r["spl"] for r in rows])
    requests = {}
    for row in rows:
        for route, (count, _) in row.get("requests", {}).items():
            requests[route] = requests.get(route, 0) + count
    hours = sum(r.get("wall_s", 0) for r in rows) / 3600
    crashed = sum(r["failure_cause"] == "agent_crash" for r in rows)
    lines = [
        "# ASCENT on full MP3D ObjectNav v1 val (%s)" % NAME, "",
        "The released ASCENT ([8f7bbf90](https://github.com/Zeying-Gong/ascent/tree/8f7bbf906c84)) end to end: its "
        "own exploration, Qwen2.5-7B planner, BLIP-2 value map, detectors and PointNav. Seed %d." %
        manifest["config"]["seed"], "",
        "| | episodes | SR | SPL |", "|---|---:|---:|---:|",
        "| **This run** | %d | **%.2f%%** [%.1f, %.1f] | **%.2f%%** [%.1f, %.1f] |" %
        (len(rows), 100 * sr, 100 * low, 100 * high, 100 * spl, 100 * spl_low, 100 * spl_high),
        "| Published (arXiv 2505.23019, Table VI) | 2195 | %.1f%% | %.1f%% |" % (100 * PAPER_SR, 100 * PAPER_SPL),
        "| Difference | | %+.2f pp | %+.2f pp |" % (100 * (sr - PAPER_SR), 100 * (spl - PAPER_SPL)), "",
        "Brackets are 95%% bootstrap intervals over episodes. Episodes scored as failures because the release "
        "crashed on them %d times: %d." % (4, crashed), "",
        "## Conditions", "",
        "- Same split, scenes, camera, body, actions, 500-step budget, navmesh rule and success rule (STOP within "
        "0.1 m of a view point) as our MP3D runs; checked against `mp3d/protocol.py` before the first episode.",
        "- Habitat-sim 0.3.1 and habitat-lab 0.3.1, as the release requires.",
        "- Seed %d for Habitat and the model host. Upstream's defaults are 100 (Habitat) and 2025 (Qwen, which "
        "decodes greedily)." % manifest["config"]["seed"],
        "- Every weight matched its SHA-256; checkout and submodules were at their pinned commits, unmodified.", "",
        "## What differs from the release's own launcher", "",
        "- One GPU (RTX 4090) instead of two: one host process serves the release's model classes, one thread each.",
        "- RedNet and Places365 are served by that host (lossless arrays) instead of loaded in every worker.",
        "- Qwen2.5-7B stays bf16; its token table and output head live in CPU RAM. An int8 copy ranks the "
        "vocabulary and the winners are scored from the full rows. 60 of 60 real prompts gave the identical answer.",
        "- Client lockfiles replaced by the host's serialisation. A failed model request stops the worker; the "
        "release's Qwen client would answer \"-1\" and continue.",
        "- No videos. Episodes run in chunks of 25 in %d processes; the policy resets at every episode." %
        manifest["config"]["workers"],
        "- GPU kernels and the rest of the machine are not the authors'; the release itself warns results vary.", ""]
    lines += table("By goal", journal.grouped(rows, "target_object"))
    lines += table("By scene", journal.grouped(rows, "scene"))
    causes = journal.grouped(rows, "failure_cause")
    lines += ["## How episodes ended (upstream's own classification)", "", "| cause | episodes |", "|---|---:|"]
    lines += ["| %s | %d |" % (k, n) for k, (n, _, _) in sorted(causes.items(), key=lambda kv: -kv[1][0])]
    lines += ["", "## Cost", "", "%d simulator steps, %d Qwen calls, %.1f worker-hours; finished %s." %
              (sum(int(r.get("num_steps", 0)) for r in rows), requests.get("qwen2_5", 0), hours,
               time.strftime("%F %T")), "", "Worker crashes recorded: %d." % sum(crashes.values()), ""]
    return "\n".join(lines), sr, spl


def report(root):
    """Write ``root/results`` from a complete run."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    done = journal.finished(root / "journals")
    expected = {(s, i) for s, ids in manifest["episodes"].items() for i in ids}
    if set(done) != expected:
        raise RuntimeError("Not a complete split: %d of %d episodes" % (len(set(done) & expected), len(expected)))
    rows = [done[k] for k in sorted(expected, key=lambda k: (k[0], int(k[1])))]
    crash_file = root / "crashes.json"
    crashes = json.loads(crash_file.read_text()) if crash_file.exists() else {}
    text, sr, spl = summary(rows, manifest, crashes)
    out = root / "results"
    out.mkdir(exist_ok=True)
    journal.write_atomic(out / "summary.md", text)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, COLUMNS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    journal.write_atomic(out / "episodes.csv", buffer.getvalue())
    record = {k: manifest[k] for k in manifest if k != "episodes"}
    record.update(episodes=len(rows), SR=sr, SPL=spl, paper={"SR": PAPER_SR, "SPL": PAPER_SPL}, crashes=crashes)
    journal.write_atomic(out / "run.json", json.dumps(record, indent=1) + "\n")
    print("FINAL: %d episodes, SR %.4f, SPL %.4f" % (len(rows), sr, spl), flush=True)
    return sr, spl


def git(folder, *args):
    return subprocess.check_output(["git", "--no-pager", "-C", str(folder), *args], text=True,
                                   stderr=subprocess.STDOUT).strip()


def write_tree(root, tree):
    """Put the results, the code that ran and the progress records into a checkout; return the changed paths."""
    record = json.loads((root / "results/run.json").read_text())
    shutil.copytree(root / "results", tree / RESULTS, dirs_exist_ok=True)
    shutil.copytree(root / "source" / CODE, tree / CODE, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    headline = "SR %.2f%%, SPL %.2f%% on 2195 episodes (published: 44.5%% / 15.5%%)" % (
        100 * record["SR"], 100 * record["SPL"])
    (tree / ENTRY).write_text(
        "# 069 - ASCENT reproduced end to end on MP3D val\n\n**Branch:** `%s`\n**Status:** done\n\n"
        "## Goal\nRun the released ASCENT on all 2,195 MP3D v1 val episodes with seed 17 and see whether its "
        "published SR 44.5 / SPL 15.5 holds.\n\n## Result\n%s. [Full tables](../../../%s/summary.md). "
        "How to run and resume: [ascent_official](../../../%s/README.md).\n" %
        (record["config"]["branch"], headline, RESULTS.as_posix(), CODE.as_posix()))
    changelog = tree / "CHANGELOG.md"
    text = changelog.read_text()
    if "069-mp3d-ascent-reproduction" not in text:
        line = ("## [Unreleased]\n\n### Added (%s, ASCENT reproduction on MP3D)\n- The released ASCENT run end to end "
                "on the full val split: %s → [entry 069](%s).\n" % (time.strftime("%F"), headline, ENTRY.as_posix()))
        changelog.write_text(text.replace("## [Unreleased]\n", line, 1))
    paths = [RESULTS, CODE, ENTRY, Path("CHANGELOG.md")]
    if (tree / TEST).exists() or (root / "source" / TEST).exists():
        if not (tree / TEST).exists():
            shutil.copy(root / "source" / TEST, tree / TEST)
        paths.append(TEST)
    return [p.as_posix() for p in paths], headline


def publish(root, attempts=30):
    """Commit only this run's files to the branch it was prepared on, and push."""
    root = Path(root)
    config = json.loads((root / "manifest.json").read_text())["config"]
    repository, branch = Path(config["repository"]), config["branch"]
    marker = root / "published"
    if marker.exists():
        return
    tree = repository
    if git(repository, "rev-parse", "--abbrev-ref", "HEAD") != branch:
        # The checkout moved on while the run was going: commit beside it, not onto whatever is checked out.
        tree = root / "publish_tree"
        if not tree.exists():
            git(repository, "fetch", "origin", branch)
            git(repository, "worktree", "add", "--detach", str(tree), "origin/" + branch)
    subject = "exp: reproduce ASCENT end to end on full MP3D val"
    if git(tree, "log", "-1", "--format=%s") != subject:
        paths, headline = write_tree(root, tree)
        git(tree, "add", "--", *paths)
        git(tree, "commit", "-m", subject, "-m",
            "- Run the pinned release with its own exploration, planner and models on one RTX 4090, seed 17.\n"
            "- Add a resumable campaign that journals every episode and shares one model host.\n"
            "- Record %s." % headline, "--", *paths)
    for attempt in range(attempts):
        try:
            git(tree, "push", "origin", "HEAD:" + branch)
            break
        except subprocess.CalledProcessError as error:
            print("push failed (%d/%d): %s" % (attempt + 1, attempts, error.output), flush=True)
            if "rejected" in error.output:
                try:
                    git(tree, "pull", "--rebase", "--autostash", "origin", branch)
                except subprocess.CalledProcessError as conflict:
                    raise RuntimeError("Results are committed but conflict with origin: %s" % conflict.output)
            if attempt == attempts - 1:
                raise
            time.sleep(60)
    marker.write_text(git(tree, "rev-parse", "HEAD") + "\n")
    print("published %s" % marker.read_text().strip(), flush=True)
