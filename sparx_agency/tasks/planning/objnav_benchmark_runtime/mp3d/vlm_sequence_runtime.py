"""Private Ollama lifecycle and measured admission for the MP3D VLM comparison."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from sparx_agency.tasks.planning.objnav_benchmark_runtime.resource_monitor import ram_sample
from sparx_agency.tasks.planning.objnav_benchmark_runtime.workstation_4090 import HOST_HEADROOM_MIB, PROFILES, require_idle_ports

TAGS = ("qwen3-vl:8b-instruct", "gemma4:12b-it-qat", "gemma4:26b-a4b-it-qat")
BASE = "5781b6970aacc0fb99e9733ed3fe563fa397687d"
TRANSPORT = "7b068f517dc46e4d9e4fa707f215c59a22c7c55b"
MP3D = Path("sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d")
WIRE_FILES = ("sparx_agency/core/mapping/topology/llm_client.py", "sparx_agency/core/mapping/topology/llm_answer_cache.py",
              str(MP3D.parent / "policy_factory.py"))
MODELS = Path.home() / "models/objnav"
BIN = MODELS / "runtimes/ollama-0.40.18/bin/ollama"
STORE = MODELS / "ollama"
HAB = Path.home() / "miniconda3/envs/objnav-habitat/bin/python"
PORT = 11461                         # Never contact or manage the system daemon on 11434.
URL = f"http://127.0.0.1:{PORT}"
PROFILE = PROFILES["mp3d"]
RESERVE = 2048
CAP = 0.88


def snapshot(repo, root):
    """Local sparse clone, not a checkout in the user's tree. Reject drift on resume."""
    src = root / "source"
    if not src.exists():
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=root) as tmp:
            clone = Path(tmp) / "source"
            subprocess.run(["git", "clone", "--local", "--no-checkout", "--quiet", repo, clone], check=True)
            for args in (["sparse-checkout", "set", "sparx_agency"], ["checkout", "--quiet", "--detach", BASE],
                         ["restore", "--source", TRANSPORT, "--worktree", "--", *WIRE_FILES]):
                subprocess.run(["git", *args], cwd=clone, check=True)
            clone.rename(src)
    git = ["git", "-C", str(src)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != BASE:
        raise ValueError(f"wrong baseline checkout: {src}")
    for args in ([BASE, "--", ".", *(f":(exclude){p}" for p in WIRE_FILES)], [TRANSPORT, "--", *WIRE_FILES]):
        subprocess.run([*git, "diff", "--exit-code", "--quiet", *args], check=True)
    if subprocess.check_output([*git, "ls-files", "--others", "--exclude-standard", "--", "sparx_agency"]):
        raise ValueError(f"unexpected untracked files in {src}/sparx_agency")
    return src


def slots(tag):
    return 1 if tag == TAGS[2] else 2


def manifest_sha256(tag):
    """Check every local blob before serving; neither a missing tag nor a short blob triggers a pull."""
    model, version = tag.split(":")
    data = (STORE / "manifests/registry.ollama.ai/library" / model / version).read_bytes()
    manifest = json.loads(data)
    for layer in [manifest["config"], *manifest["layers"]]:
        blob = STORE / "blobs" / layer["digest"].replace(":", "-")
        if blob.stat().st_size != layer["size"]:
            raise ValueError(f"incomplete model blob: {blob}")
    return hashlib.sha256(data).hexdigest()


def environment(src, tag, answers):
    # Do not inherit policy overrides, proxy settings, alternate Python packages, or answer replay.
    env = {key: os.environ[key] for key in ("HOME", "USER", "LANG", "XDG_RUNTIME_DIR", "TMPDIR") if key in os.environ}
    env.update(PATH=f"{BIN.parent}:/usr/local/bin:/usr/bin:/bin", PYTHONPATH=str(src), PYTHONNOUSERSITE="1",
               NO_PROXY="127.0.0.1,localhost", OBJNAV_REPO=str(src), HAB_PY=str(HAB),
               SPLIT="val", SEED="17", VALIDATE_STARTS="1", EXCLUDE_UNREACHABLE="0", SEGMENTATION="0",
               PERCEPTION="ground-truth", GPU_PLAN="auto", GPU_DEVICE="0", GPU_PLAN_YOLO="cpu", YOLO_VRAM_MIB="0",
               HABITAT_RENDER="gpu", HABITAT_VRAM_MIB=str(PROFILE.renderer_mib), GPU_RESERVE_MIB=str(RESERVE),
               VRAM_CAP=str(CAP), CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               OLLAMA_MODE="external", OLLAMA_HOST=URL.removeprefix("http://"), OLLAMA_MODELS=str(STORE),
               OLLAMA_MODELS_DIR=str(STORE), OLLAMA_NO_CLOUD="1", OLLAMA_NUM_PARALLEL=str(slots(tag)),
               OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_CONTEXT_LENGTH="4096", OLLAMA_KV_CACHE_TYPE="q8_0",
               OLLAMA_FLASH_ATTENTION="1", OLLAMA_KEEP_ALIVE="30m", LLM_KEEP_ALIVE="30m", LLM_EXCLUSIVE="0",
               LLM_BACKEND="ollama", LLM_BASE_URL=URL, LLM_MODEL=tag, LLM_NUM_CTX="4096", LLM_MAX_TOKENS="32",
               LLM_NUM_BATCH="256", LLM_TIMEOUT_S="120", LLM_SEED="17", LLM_TEMPERATURE="0",
               LLM_ANSWERS_RECORD=str(answers), LLM_ANSWERS_REPLAY="", OBJNAV_RESOURCE_MONITOR="1")
    if tag.startswith("gemma4:"):
        env["LLM_VISION_THINK"] = "0"
    return env


def memory():
    out = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.total,memory.used,memory.free",
                                   "--format=csv,noheader,nounits"], text=True, timeout=10)
    return tuple(map(int, out.strip().split(",")))


def admission(total, used, free, available_ram, cpus, requests, *, profile=PROFILE):
    """All limits apply simultaneously, including the shard pool's next-renderer gate."""
    gpu = min(int(total * CAP) - used, free - RESERVE) // profile.renderer_mib
    host = int((available_ram - HOST_HEADROOM_MIB) // (profile.worker_ram_gib * 1024))
    jobs = min(gpu, host, cpus - 1, 4 * requests)  # no unbounded backlog behind one inference server
    if jobs < 1:
        raise ValueError(f"no safe Habitat worker: GPU allows {gpu}, RAM allows {host}, {cpus} CPUs")
    return jobs


@contextmanager
def managed(argv, **kwargs):
    """Signal only a process we started; the benchmark launcher handles its own shards."""
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, **kwargs)
    try:
        yield p
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=100)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def api(path, *, port=PORT):
    with urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as response:
        return json.load(response)


def tag_digest(tag, *, port=PORT):
    # Ollama's served model identity is NOT the hash of its on-disk manifest serialization.
    matches = [m["digest"] for m in api("/api/tags", port=port)["models"] if m["name"] == tag]
    if len(matches) != 1 or not matches[0]:
        raise ValueError(f"missing or ambiguous tag {tag} on the private server")
    return matches[0]


@contextmanager
def private_server(src, tag, env, log, *, port=PORT):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.gpu_plan import llm_need_mib, VLM_VISION_WORKSPACE_MIB
    if env['OLLAMA_HOST'] != f'127.0.0.1:{port}':
        raise ValueError('private server host differs from its readiness probe')
    require_idle_ports((port,))
    total, _, free = memory()
    estimate = llm_need_mib([tag], STORE, parallel=slots(tag))[0] + VLM_VISION_WORKSPACE_MIB
    if total < 23 * 1024 or free < estimate + RESERVE:
        raise ValueError(f"cold {tag} needs ~{estimate} MiB plus {RESERVE} MiB reserve; {free} MiB free")
    with managed([BIN, "serve"], cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT) as server:
        for _ in range(60):
            if server.poll() is not None:
                raise RuntimeError(f"private Ollama exited {server.returncode}; see {log.name}")
            try:
                version = api("/api/version", port=port)["version"]
                break
            except (OSError, URLError):
                time.sleep(1)
        else:
            raise RuntimeError(f"private Ollama did not start; see {log.name}")
        if version != "0.40.18" or not Path(f"/proc/{server.pid}/exe").samefile(BIN):
            raise ValueError("unexpected private Ollama executable/version")
        yield server


def image_probe(view_count=3):
    """Executed by Habitat Python with the snapshot on PYTHONPATH, outside the scored episodes."""
    import numpy as np
    from sparx_agency.core.mapping.topology.llm_client import LLMClient, LLMConfig
    from sparx_agency.core.planning.object_search.frontier_views.scoring import ask_frontier, marked_view

    def ask(i):
        cfg = LLMConfig.from_env(vision=True)
        view = marked_view(np.full((480, 640, 3), 64 * i, dtype=np.uint8), (160, 120, 400, 320))
        return ask_frontier(LLMClient(cfg), "chair", [view] * view_count)

    with ThreadPoolExecutor(max_workers=int(os.environ["OLLAMA_NUM_PARALLEL"])) as pool:
        print(f"full-size {view_count}-view GPU probe:", list(pool.map(ask, range(int(os.environ["OLLAMA_NUM_PARALLEL"])))), flush=True)


def resident_gpu_model(tag, digest, *, port=PORT):
    """Require the requested digest to be fully GPU-resident after actual image inference."""
    models = api("/api/ps", port=port)["models"]
    if len(models) != 1 or models[0]["name"] != tag or models[0]["digest"] != digest:
        raise ValueError(f"wrong model resident on port {port}: {models}")
    model = models[0]
    if not 0 < model["size_vram"] == model["size"] or model["context_length"] not in (4096, 4096 * slots(tag)):
        raise ValueError(f"{tag} is not fully GPU-resident with the requested context: {model}")
    return model


def warm_admission(src, tag, digest, env, *, profile=PROFILE):
    """Prove full offload, sample through real image prefill and admit against peak, not idle VRAM."""
    peak, lowest = 0, float("inf")
    with managed([HAB, str(Path(__file__).resolve()), "--image-probe"], cwd=src, env=env) as probe:
        deadline = time.monotonic() + 300
        while True:
            total, used, free = memory()
            peak, lowest = max(peak, used), min(lowest, free)
            if probe.poll() is not None:
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"{tag} image probe timed out")
            time.sleep(0.5)
        if probe.returncode:
            raise RuntimeError(f"{tag} failed the image probe (exit {probe.returncode})")
    model = resident_gpu_model(tag, digest)
    used_ram, total_ram = ram_sample()
    jobs = admission(total, peak, lowest, total_ram - used_ram, len(os.sched_getaffinity(0)), slots(tag), profile=profile)
    return {"model": model, "slots": slots(tag), "peak_used_mib": peak, "min_free_mib": lowest,
            "available_ram_mib": int(total_ram - used_ram), "admitted_jobs": jobs}


if __name__ == "__main__" and sys.argv[1:2] == ["--image-probe"]:
    image_probe(int(sys.argv[2]) if len(sys.argv) == 3 else 3)
