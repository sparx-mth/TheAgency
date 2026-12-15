#!/usr/bin/env python3
"""Dynamic hardware-scaling parallel runner for the 7-block MP3D frontier clustering ablation.

Runs `baseline` followed by all 7 candidate frontier clustering blocks (8 variants total)
against the exact 500 locked MP3D ObjectNav episodes in `locked_500_episodes.json`.

Design guarantees:
- Target compute profile: RTX 4090 (24 GiB VRAM) / Intel Core i9 / 64 GiB RAM.
- Zero hardcoded laptop specs: dynamically probes GPU VRAM (`nvidia-smi`), system RAM
  (`free -b`), and CPU cores at runtime, and runs a 5-episode calibration pass to measure
  per-worker VRAM/RAM footprint before choosing parallel worker count (preserving ~3.5-4 GiB
  headroom to prevent OOM stalls). Explicit `--workers N` override is also supported.
- Strict isolation: passes `--clustering-block <name>` as the sole delta across variants,
  verified via shared-config SHA-256 locks (`variant_lock.json`).
- Atomic per-episode JSONL checkpointing (`<output>/<block>/episodes.jsonl`) with crash
  resumability enabled by default (`--resume`).
- Lightweight `--dry-run` mode validates manifest, config isolation, real CPU clustering
  execution, JSONL writing, and report generation in seconds without touching the GPU.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from urllib.error import URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_mp3d_ablation_manifest import (
    DEFAULT_COUNT,
    DEFAULT_OUTPUT as DEFAULT_MANIFEST_PATH,
    DEFAULT_SEED as DEFAULT_MANIFEST_SEED,
    MP3D_V1_VAL_SCENES,
    discover_mp3d_episodes_dir,
    ensure_manifest,
    validate_manifest,
    write_json_atomically,
)
from analyze_clustering_ablation import analyze_run, _write_text_atomically
from sparx_agency.core.planning.exploration.frontier_partitions import PARTITIONS, partition_cells

DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "clustering_ablation_7blocks"
DEFAULT_VLM_MODEL = "qwen2.5vl:7b"
DEFAULT_LLM_PORT = 11450
DEFAULT_DETECTOR_PORT = 18093
DEFAULT_SEED = 17
DEFAULT_PERCEPTION = "service"
DEFAULT_OLLAMA_SLOTS = 2
DEFAULT_CHUNK_SIZE = 20

# Dynamic sizing guardrails targeting high-spec 24 GiB VRAM / 64 GiB RAM compute machines.
DEFAULT_VRAM_HEADROOM_MIB = 3584   # 3.5 GiB VRAM safety margin
DEFAULT_RAM_HEADROOM_MIB = 4096    # 4.0 GiB host RAM safety margin
MIN_WORKER_VRAM_MIB = 900          # Floor if calibration delta under-reads lazily allocated buffers
MIN_WORKER_RAM_MIB = 2048          # Floor per MP3D Habitat process RSS
DEFAULT_EST_WORKER_VRAM_MIB = 1400
DEFAULT_EST_WORKER_RAM_MIB = 5120
MAX_AUTO_WORKERS = 8
CALIBRATION_EPISODES = 5


@dataclass(frozen=True)
class HardwareSnapshot:
    gpu_name: str
    vram_total_mib: int
    vram_used_mib: int
    vram_free_mib: int
    ram_total_mib: int
    ram_used_mib: int
    ram_available_mib: int
    cpu_cores: int


def _parse_free_b_output(text: str) -> Tuple[int, int, int]:
    """Parse `free -b` stdout into (total_mib, used_mib, available_mib)."""
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0].rstrip(":").lower() == "mem" and len(parts) >= 7:
            total_b = int(parts[1])
            used_b = int(parts[2])
            avail_b = int(parts[6])
            mib = 1024 * 1024
            return total_b // mib, used_b // mib, avail_b // mib
    raise ValueError(f"Could not parse Mem row from `free -b` output: {text!r}")


def _ram_from_proc_meminfo() -> Tuple[int, int, int]:
    """Fallback RAM reader via /proc/meminfo returning (total_mib, used_mib, available_mib)."""
    values: Dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as stream:
        for line in stream:
            if ":" in line:
                key, rest = line.split(":", 1)
                values[key.strip()] = int(rest.split()[0])  # KiB
    total_mib = values["MemTotal"] // 1024
    avail_mib = values.get("MemAvailable", values.get("MemFree", 0)) // 1024
    used_mib = max(0, total_mib - avail_mib)
    return total_mib, used_mib, avail_mib


def probe_ram_mib() -> Tuple[int, int, int]:
    """Inspect system RAM dynamically using `free -b` with `/proc/meminfo` fallback."""
    try:
        out = subprocess.check_output(["free", "-b"], text=True, timeout=10)
        return _parse_free_b_output(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        return _ram_from_proc_meminfo()


def probe_gpu_mib(gpu_device: int = 0) -> Tuple[str, int, int, int]:
    """Inspect GPU VRAM dynamically via `nvidia-smi`, returning (name, total, used, free) MiB."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i", str(gpu_device),
            "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    first_line = out.splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 4:
        raise ValueError(f"Unexpected nvidia-smi output: {first_line!r}")
    return parts[0], int(float(parts[1])), int(float(parts[2])), int(float(parts[3]))


def probe_hardware(gpu_device: int = 0) -> HardwareSnapshot:
    """Dynamically probe the execution machine's GPU VRAM, host RAM, and CPU cores."""
    gpu_name, v_total, v_used, v_free = probe_gpu_mib(gpu_device)
    r_total, r_used, r_avail = probe_ram_mib()
    try:
        cpu_cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cpu_cores = os.cpu_count() or 1
    return HardwareSnapshot(
        gpu_name=gpu_name,
        vram_total_mib=v_total,
        vram_used_mib=v_used,
        vram_free_mib=v_free,
        ram_total_mib=r_total,
        ram_used_mib=r_used,
        ram_available_mib=r_avail,
        cpu_cores=max(1, int(cpu_cores)),
    )


def compute_optimal_workers(
    hw: HardwareSnapshot,
    *,
    worker_vram_mib: int,
    worker_ram_mib: int,
    services_vram_mib: int = 0,
    services_ram_mib: int = 0,
    vram_headroom_mib: int = DEFAULT_VRAM_HEADROOM_MIB,
    ram_headroom_mib: int = DEFAULT_RAM_HEADROOM_MIB,
    max_workers: int = MAX_AUTO_WORKERS,
) -> Dict[str, Any]:
    """Compute safe parallel worker count preserving VRAM & RAM headroom against OOM stalls."""
    eff_worker_vram = max(MIN_WORKER_VRAM_MIB, int(worker_vram_mib))
    eff_worker_ram = max(MIN_WORKER_RAM_MIB, int(worker_ram_mib))

    usable_vram = max(0, int(hw.vram_free_mib) - int(services_vram_mib) - int(vram_headroom_mib))
    usable_ram = max(0, int(hw.ram_available_mib) - int(services_ram_mib) - int(ram_headroom_mib))

    by_vram = max(1, usable_vram // eff_worker_vram)
    by_ram = max(1, usable_ram // eff_worker_ram)
    # Reserve 2 logical cores for shared VLM/detector inference and OS scheduling.
    by_cpu = max(1, (int(hw.cpu_cores) - 2) // 2) if int(hw.cpu_cores) >= 4 else 1

    workers = max(1, min(by_vram, by_ram, by_cpu, int(max_workers)))
    return {
        "workers": workers,
        "by_vram": by_vram,
        "by_ram": by_ram,
        "by_cpu": by_cpu,
        "max_workers_cap": int(max_workers),
        "usable_vram_mib": usable_vram,
        "usable_ram_mib": usable_ram,
        "effective_worker_vram_mib": eff_worker_vram,
        "effective_worker_ram_mib": eff_worker_ram,
        "vram_headroom_mib": int(vram_headroom_mib),
        "ram_headroom_mib": int(ram_headroom_mib),
    }


def _process_tree_rss_mib(root_pid: int) -> int:
    """Measure total resident set size (MiB) of `root_pid` and its direct/indirect children via /proc."""
    children: Dict[int, List[int]] = {}
    rss_kib: Dict[int, int] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as stream:
                ppid = -1
                vm_rss = 0
                for line in stream:
                    if line.startswith("PPid:"):
                        ppid = int(line.split()[1])
                    elif line.startswith("VmRSS:"):
                        vm_rss = int(line.split()[1])
                children.setdefault(ppid, []).append(pid)
                rss_kib[pid] = vm_rss
        except (OSError, ValueError):
            continue
    total_kib = 0
    stack = [root_pid]
    seen: Set[int] = set()
    while stack:
        curr = stack.pop()
        if curr in seen:
            continue
        seen.add(curr)
        total_kib += rss_kib.get(curr, 0)
        stack.extend(children.get(curr, ()))
    return total_kib // 1024


def discover_interpreter(env_var: str, candidates: Sequence[Path], fallback: Optional[Path] = None) -> Path:
    """Discover an executable Python interpreter from env var or known workstation paths."""
    explicit = os.environ.get(env_var)
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return path
        raise FileNotFoundError(f"{env_var}={explicit} is not an executable file")
    for cand in candidates:
        path = cand.expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return path
    if fallback is not None:
        return fallback
    raise FileNotFoundError(
        f"Could not locate {env_var}. Checked: {', '.join(str(c) for c in candidates)}. "
        f"Export {env_var}=/path/to/python."
    )


def discover_mp3d_scenes_dir(explicit: Optional[Path] = None) -> Path:
    """Locate Habitat's scene_datasets directory containing `mp3d/`."""
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser())
    if os.environ.get("MP3D_SCENES_DIR"):
        candidates.append(Path(os.environ["MP3D_SCENES_DIR"]).expanduser())
    if os.environ.get("DATA"):
        candidates.append(Path(os.environ["DATA"]).expanduser() / "scene_datasets")
    candidates.append(Path.home() / "datasets" / "scene_datasets")
    candidates.append(REPO_ROOT / "data" / "scene_datasets")

    for cand in candidates:
        resolved = cand.resolve()
        if (resolved / "mp3d").is_dir():
            return resolved
    raise FileNotFoundError(
        f"MP3D scene_datasets directory (containing mp3d/) not found. "
        f"Searched: {', '.join(str(c) for c in candidates)}. Set --scenes-dir or MP3D_SCENES_DIR."
    )


def _http_ok(url: str, timeout: float = 3.0) -> bool:
    try:
        with urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (OSError, URLError):
        return False


def _wait_for_http(url: str, timeout_s: float, label: str, proc: Optional[subprocess.Popen] = None) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{label} exited prematurely with code {proc.returncode}")
        if _http_ok(url, timeout=3.0):
            return
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting {timeout_s:.0f}s for {label} at {url}")


class ServiceManager:
    """Manage shared Ollama VLM and optional MP3D YOLO-World detector across all 8 variants."""

    def __init__(
        self,
        *,
        run_dir: Path,
        hab_py: Path,
        detect_py: Optional[Path],
        vlm_model: str,
        llm_port: int,
        ollama_slots: int,
        perception: str,
        detector_port: int,
        gpu_device: int,
    ) -> None:
        self.run_dir = run_dir
        self.hab_py = hab_py
        self.detect_py = detect_py
        self.vlm_model = vlm_model
        self.llm_url = os.environ.get("LLM_BASE_URL") or f"http://127.0.0.1:{llm_port}"
        self.llm_port = llm_port
        self.ollama_slots = int(ollama_slots)
        self.perception = perception
        self.detector_url = f"http://127.0.0.1:{detector_port}"
        self.detector_port = detector_port
        self.gpu_device = int(gpu_device)
        self._procs: List[Tuple[str, subprocess.Popen]] = []
        self._log_handles: List[Any] = []

    def _service_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        # Never source or leak ROS variables into benchmark processes.
        for key in list(env):
            if key.startswith(("ROS_", "AMENT_", "COLCON_", "RMW_")):
                env.pop(key, None)
        models_root = Path(env.get("MODELS", str(Path.home() / "models" / "objnav"))).expanduser()
        ollama_models = env.get("OLLAMA_MODELS_DIR") or env.get("OLLAMA_MODELS")
        if not ollama_models and (models_root / "ollama").is_dir():
            ollama_models = str(models_root / "ollama")
        env.update({
            "PYTHONPATH": str(REPO_ROOT),
            "NO_PROXY": "127.0.0.1,localhost",
            "CUDA_VISIBLE_DEVICES": str(self.gpu_device),
            "LLM_BACKEND": env.get("LLM_BACKEND", "ollama"),
            "LLM_BASE_URL": self.llm_url,
            "LLM_MODEL": self.vlm_model,
            "LLM_NUM_CTX": env.get("LLM_NUM_CTX", "4096"),
            "LLM_NUM_BATCH": env.get("LLM_NUM_BATCH", "256"),
            "LLM_MAX_TOKENS": env.get("LLM_MAX_TOKENS", "32"),
            "LLM_TIMEOUT_S": env.get("LLM_TIMEOUT_S", "120"),
            "LLM_TEMPERATURE": "0",
            "LLM_KEEP_ALIVE": env.get("LLM_KEEP_ALIVE", "30m"),
            "LLM_EXCLUSIVE": "0",
            "LLM_ANSWERS_REPLAY": "",
            "OLLAMA_NUM_PARALLEL": str(self.ollama_slots),
            "OLLAMA_MAX_LOADED_MODELS": "1",
            "OLLAMA_FLASH_ATTENTION": "1",
            "OLLAMA_KV_CACHE_TYPE": "q8_0",
            "OLLAMA_CONTEXT_LENGTH": env.get("LLM_NUM_CTX", "4096"),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "HABITAT_SIM_LOG": "quiet",
            "MAGNUM_LOG": "quiet",
        })
        if ollama_models:
            env["OLLAMA_MODELS"] = ollama_models
        return env

    def start(self) -> Dict[str, str]:
        svc_dir = self.run_dir / "services"
        svc_dir.mkdir(parents=True, exist_ok=True)
        env = self._service_env()

        # 1. VLM (Ollama)
        if _http_ok(f"{self.llm_url}/api/tags"):
            print(f"[services] Reusing live Ollama server at {self.llm_url}", flush=True)
        else:
            ollama_bin = shutil.which("ollama")
            if not ollama_bin:
                raise FileNotFoundError("`ollama` binary not found on PATH and no server answering at " + self.llm_url)
            host_port = self.llm_url.replace("http://", "").replace("https://", "")
            ollama_env = dict(env, OLLAMA_HOST=host_port)
            log_file = (svc_dir / "ollama.log").open("a", encoding="utf-8")
            self._log_handles.append(log_file)
            print(f"[services] Starting native Ollama at {self.llm_url} (model={self.vlm_model}, slots={self.ollama_slots})", flush=True)
            proc = subprocess.Popen([ollama_bin, "serve"], env=ollama_env, stdout=log_file, stderr=subprocess.STDOUT)
            self._procs.append(("ollama", proc))
            _wait_for_http(f"{self.llm_url}/api/tags", 120.0, "Ollama", proc=proc)

        # Ensure VLM model is present and warmed on GPU before calibration.
        with urlopen(f"{self.llm_url}/api/tags", timeout=10) as resp:
            tags_data = json.load(resp)
        have_models = {m.get("name") for m in tags_data.get("models", [])}
        if self.vlm_model not in have_models and f"{self.vlm_model}:latest" not in have_models:
            ollama_bin = shutil.which("ollama")
            if not ollama_bin:
                raise RuntimeError(f"Model {self.vlm_model} not found on {self.llm_url} and `ollama` CLI unavailable")
            print(f"[services] Pulling {self.vlm_model} on {self.llm_url}...", flush=True)
            pull_env = dict(env, OLLAMA_HOST=self.llm_url.replace("http://", "").replace("https://", ""))
            subprocess.run([ollama_bin, "pull", self.vlm_model], env=pull_env, check=True)

        # Warm up model residency so pre-calibration VRAM snapshot includes the VLM weights + KV cache.
        warm_payload = json.dumps({
            "model": self.vlm_model,
            "stream": False,
            "keep_alive": env["LLM_KEEP_ALIVE"],
            "messages": [],
            "options": {"num_ctx": int(env["LLM_NUM_CTX"]), "num_batch": int(env["LLM_NUM_BATCH"])},
        }).encode("utf-8")
        req = Request(f"{self.llm_url}/api/chat", data=warm_payload, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=300) as resp:
            resp.read()
        print(f"[services] VLM warmed: {self.vlm_model} @ {self.llm_url}", flush=True)

        # 2. Detector (when --perception service)
        if self.perception == "service":
            vocab = subprocess.check_output(
                [str(self.hab_py), "-m", "sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.run",
                 "--agent", "rpt", "--print-vocabulary"],
                cwd=str(REPO_ROOT),
                env=env,
                text=True,
            ).strip().splitlines()[-1]
            if _http_ok(f"{self.detector_url}/health"):
                with urlopen(f"{self.detector_url}/health", timeout=10) as resp:
                    served = ",".join(json.load(resp).get("classes", []))
                if served != vocab:
                    raise RuntimeError(
                        f"Detector at {self.detector_url} serves mismatched vocabulary ({served!r}); "
                        f"choose another --detector-port or stop the conflicting server."
                    )
                print(f"[services] Reusing live MP3D detector at {self.detector_url}", flush=True)
            else:
                if self.detect_py is None:
                    raise FileNotFoundError("DETECT_PY is required to start the YOLO-World detector service")
                models_root = Path(os.environ.get("MODELS", str(Path.home() / "models" / "objnav"))).expanduser()
                yolo_weights = Path(os.environ.get("YOLO_WEIGHTS", str(models_root / "yolov8x-worldv2.pt"))).expanduser()
                if not yolo_weights.is_file() and (REPO_ROOT / "yolov8x-worldv2.pt").is_file():
                    yolo_weights = REPO_ROOT / "yolov8x-worldv2.pt"
                if not yolo_weights.is_file():
                    raise FileNotFoundError(f"YOLO-World weights not found at {yolo_weights}; set YOLO_WEIGHTS or use --perception ground-truth")
                det_args = [
                    str(self.detect_py), "-u", "-m",
                    "sparx_agency.tasks.mapping.scene_graph.serve.detection_server",
                    "--backend", os.environ.get("DETECTOR_BACKEND", "yolo_world"),
                    "--device", f"cuda:{self.gpu_device}",
                    "--host", "127.0.0.1",
                    "--port", str(self.detector_port),
                    "--conf", os.environ.get("DETECTOR_CONF", "0.05"),
                    "--torch-threads", "2",
                    "--classes", vocab,
                    "--model", str(yolo_weights),
                    "--allow-shared-gpu",
                ]
                clip_weights = Path(os.environ.get("CLIP_WEIGHTS", str(models_root / "clip" / "ViT-B-32.pt"))).expanduser()
                if clip_weights.is_file():
                    det_args.extend(["--clip-model", str(clip_weights)])
                det_log = (svc_dir / "detector.log").open("a", encoding="utf-8")
                self._log_handles.append(det_log)
                print(f"[services] Starting MP3D YOLO-World detector at {self.detector_url}", flush=True)
                det_proc = subprocess.Popen(det_args, cwd=str(REPO_ROOT), env=env, stdout=det_log, stderr=subprocess.STDOUT)
                self._procs.append(("detector", det_proc))
                _wait_for_http(f"{self.detector_url}/health", 300.0, "MP3D detector", proc=det_proc)
                print(f"[services] Detector ready: {self.detector_url}", flush=True)

        return env

    def stop(self) -> None:
        for label, proc in reversed(self._procs):
            if proc.poll() is None:
                print(f"[services] Stopping {label} (pid {proc.pid})", flush=True)
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        self._procs.clear()
        for handle in self._log_handles:
            try:
                handle.close()
            except OSError:
                pass
        self._log_handles.clear()


class AtomicEpisodeLog:
    """Thread-safe, crash-resumable atomic per-episode JSONL checkpoint writer."""

    def __init__(self, path: Path, *, valid_pairs: Set[Tuple[str, str]], allow_dry_run: bool) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.completed: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._load_existing(valid_pairs=valid_pairs, allow_dry_run=allow_dry_run)

    def _load_existing(self, *, valid_pairs: Set[Tuple[str, str]], allow_dry_run: bool) -> None:
        if not self.path.is_file():
            return
        raw_bytes = self.path.read_bytes()
        if not raw_bytes:
            return
        lines = raw_bytes.splitlines()
        good_lines: List[bytes] = []
        torn_repaired = False
        for idx, raw_line in enumerate(lines):
            text = raw_line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError:
                if idx == len(lines) - 1:
                    # Tolerate & truncate a torn trailing write after an abrupt power/OOM crash.
                    torn_repaired = True
                    break
                raise ValueError(f"Corrupt non-trailing JSONL line {idx + 1} in {self.path}")
            if bool(row.get("dry_run")) and not allow_dry_run:
                raise ValueError(
                    f"Refusing to resume a real run over dry-run records in {self.path}. "
                    f"Use a clean --output directory or --no-resume."
                )
            pair = (str(row["scene_id"]), str(row["episode_id"]))
            if pair not in valid_pairs:
                raise ValueError(
                    f"Existing checkpoint {self.path} contains episode {pair} outside locked_500_episodes.json"
                )
            if pair not in self.completed:
                self.completed[pair] = row
                good_lines.append(raw_line)
        if torn_repaired:
            repaired = b"\n".join(good_lines) + (b"\n" if good_lines else b"")
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=self.path.name + ".repair.", suffix=".tmp")
            with os.fdopen(fd, "wb") as stream:
                stream.write(repaired)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, str(self.path))

    def append(self, row: Mapping[str, Any]) -> bool:
        pair = (str(row["scene_id"]), str(row["episode_id"]))
        serialized = (json.dumps(dict(row), separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        with self._lock:
            if pair in self.completed:
                return False
            with self.path.open("ab") as stream:
                stream.write(serialized)
                stream.flush()
                os.fsync(stream.fileno())
            self.completed[pair] = dict(row)
            return True


def normalize_mp3d_episode_row(raw_row: Mapping[str, Any], *, clustering_block: str) -> Dict[str, Any]:
    """Convert a raw `mp3d.run` EpisodeRecord JSON row into the standardized ablation JSONL schema."""
    policy_info = ((raw_row.get("agent_info") or {}).get("policy")) or {}
    f_search = policy_info.get("frontier_search") or {}
    exp_metrics = policy_info.get("exploration_metrics") or {}
    latencies = exp_metrics.get("latency") or {}
    fc_lat = latencies.get("frontier_clustering") or {}

    clustering_ms = f_search.get("clustering_ms_mean")
    if clustering_ms is None and fc_lat.get("count"):
        clustering_ms = float(fc_lat["total_ms"]) / max(1, int(fc_lat["count"]))
    clustering_ms = float(clustering_ms or 0.0)

    clustering_ms_total = f_search.get("clustering_ms_total")
    if clustering_ms_total is None and fc_lat.get("total_ms") is not None:
        clustering_ms_total = float(fc_lat["total_ms"])
    clustering_ms_total = float(clustering_ms_total or 0.0)

    cluster_count = float(f_search.get("cluster_count_mean", 0.0) or 0.0)
    counts_dict = f_search.get("counts") or {}
    frontier_nodes_total = int(sum(int(v) for v in counts_dict.values())) if isinstance(counts_dict, dict) else 0

    dtg = raw_row.get("distance_to_goal_m")
    if dtg is not None and not math.isfinite(float(dtg)):
        dtg = None

    return {
        "clustering_block": clustering_block,
        "scene_id": str(raw_row["scene_id"]),
        "episode_id": str(raw_row["episode_id"]),
        "goal_category": str(raw_row["target_category"]),
        "success": bool(raw_row["success"]),
        "spl": round(float(raw_row["spl"]), 6),
        "soft_spl": round(float(raw_row["soft_spl"]), 6),
        "num_steps": int(raw_row["steps"]),
        "distance_to_goal": None if dtg is None else round(float(dtg), 4),
        "cluster_count": round(cluster_count, 4),
        "cluster_count_max": int(f_search.get("cluster_count_max", 0) or 0),
        "frontier_nodes_total": frontier_nodes_total,
        "vlm_calls": int(f_search.get("calls", 0) or 0),
        "clustering_ms": round(clustering_ms, 4),
        "clustering_ms_total": round(clustering_ms_total, 4),
        "wall_time_sec": round(float(raw_row["wall_s"]), 4),
        "termination_reason": str(raw_row.get("termination") or "unknown"),
        "stop_called": bool(raw_row.get("stop_called", False)),
        "path_length_m": round(float(raw_row.get("path_length_m", 0.0) or 0.0), 4),
        "shortest_path_m": round(float(raw_row.get("shortest_path_m", 0.0) or 0.0), 4),
        "revisits_0_5m_cells": int(exp_metrics.get("revisits_0_5m_cells", 0) or 0),
        "immediate_turn_reversals": int(exp_metrics.get("immediate_turn_reversals", 0) or 0),
        "consecutive_same_turns": int(exp_metrics.get("consecutive_same_turns", 0) or 0),
        "no_progress_actions": int(exp_metrics.get("no_translation_or_coverage_actions", 0) or 0),
        "agent_error": raw_row.get("agent_error"),
        "dry_run": False,
    }


def _shared_config_digest(shared_config: Mapping[str, Any]) -> str:
    canonical = json.dumps(shared_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_shared_config_metadata(args: argparse.Namespace) -> Dict[str, Any]:
    """Assemble the invariant configuration dict shared across all 8 clustering variants."""
    return {
        "benchmark": "mp3d_v1",
        "split": "val",
        "agent": "rpt",
        "explorer": "frontier",
        "perception": args.perception,
        "vlm_model": args.vlm_model,
        "seed": int(args.seed),
        "llm_temperature": 0,
        "llm_num_ctx": int(os.environ.get("LLM_NUM_CTX", "4096")),
        "llm_max_tokens": int(os.environ.get("LLM_MAX_TOKENS", "32")),
        "validate_starts": bool(args.validate_starts),
        "lean_records": True,
        "max_steps": 500,
    }


def _build_scene_chunks(
    episodes: Sequence[Mapping[str, Any]],
    completed: Set[Tuple[str, str]],
    chunk_size: int,
) -> List[Tuple[str, int, List[str]]]:
    """Group remaining uncompleted episodes by scene into balanced parallel worker chunks."""
    by_scene: Dict[str, List[str]] = {}
    for entry in episodes:
        pair = (str(entry["scene_id"]), str(entry["episode_id"]))
        if pair in completed:
            continue
        by_scene.setdefault(pair[0], []).append(pair[1])

    chunks: List[Tuple[str, int, List[str]]] = []
    for scene in sorted(by_scene):
        eids = by_scene[scene]
        for idx, start in enumerate(range(0, len(eids), max(1, int(chunk_size)))):
            chunks.append((scene, idx, eids[start:start + int(chunk_size)]))
    # Largest chunks first to minimize tail straggler latency.
    chunks.sort(key=lambda item: (-len(item[2]), item[0], item[1]))
    return chunks


def _run_mp3d_chunk(
    *,
    block_name: str,
    scene_id: str,
    chunk_tag: str,
    episode_ids: Sequence[str],
    worker_dir: Path,
    hab_py: Path,
    episodes_dir: Path,
    scenes_dir: Path,
    service_env: Mapping[str, str],
    args: argparse.Namespace,
    checkpoint: AtomicEpisodeLog,
    sample_resources: bool = False,
) -> Dict[str, Any]:
    """Execute one MP3D chunk subprocess, streaming completed rows into the atomic checkpoint."""
    worker_dir.mkdir(parents=True, exist_ok=True)
    log_path = worker_dir / "worker.console.log"
    worker_jsonl = worker_dir / "episodes.jsonl"

    cmd = [
        str(hab_py), "-u", "-m",
        "sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.run",
        "--version", "v1",
        "--split", "val",
        "--episodes-dir", str(episodes_dir),
        "--scenes-dir", str(scenes_dir),
        "--output", str(worker_dir),
        "--agent", "rpt",
        "--explorer", "frontier",
        "--clustering-block", block_name,
        "--seed", str(args.seed),
        "--gpu-device", str(args.gpu_device),
        "--allow-shared-gpu",
        "--lean",
        "--scenes", scene_id,
        "--episode-ids", *episode_ids,
    ]
    if args.validate_starts:
        cmd.append("--validate-starts")
    if args.perception == "ground-truth":
        cmd.extend(["--perception", "ground-truth"])
    else:
        cmd.extend([
            "--perception", "service",
            "--detector-url", f"http://127.0.0.1:{args.detector_port}",
            "--detector-backend", os.environ.get("DETECTOR_BACKEND", "yolo_world"),
        ])
    if (worker_dir / "run.json").is_file() and worker_jsonl.is_file():
        cmd.append("--resume")

    ingested_lines = 0
    peak_vram_used = 0
    peak_rss_mib = 0

    def ingest_new_rows() -> None:
        nonlocal ingested_lines
        if not worker_jsonl.is_file():
            return
        with worker_jsonl.open("r", encoding="utf-8") as stream:
            all_lines = stream.readlines()
        for raw_line in all_lines[ingested_lines:]:
            text = raw_line.strip()
            if not text:
                continue
            try:
                raw_row = json.loads(text)
            except json.JSONDecodeError:
                break  # Partial write in progress; retry on next poll
            norm = normalize_mp3d_episode_row(raw_row, clustering_block=block_name)
            checkpoint.append(norm)
            ingested_lines += 1

    with log_path.open("a", encoding="utf-8") as console:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=dict(service_env),
            stdout=console,
            stderr=subprocess.STDOUT,
        )
        while proc.poll() is None:
            ingest_new_rows()
            if sample_resources:
                try:
                    _, used, _ = probe_gpu_mib(args.gpu_device)[1:]
                    peak_vram_used = max(peak_vram_used, used)
                except (OSError, subprocess.SubprocessError, ValueError):
                    pass
                peak_rss_mib = max(peak_rss_mib, _process_tree_rss_mib(proc.pid))
            time.sleep(0.5 if sample_resources else 2.0)

    ingest_new_rows()
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed for block={block_name} chunk={chunk_tag} (scene={scene_id}, exit={proc.returncode}). "
            f"Inspect {log_path}"
        )
    return {
        "block": block_name,
        "scene_id": scene_id,
        "chunk_tag": chunk_tag,
        "episodes_requested": len(episode_ids),
        "peak_vram_used_mib": peak_vram_used,
        "peak_rss_mib": peak_rss_mib,
    }


def _verify_policy_isolation_in_process(variants: Sequence[str], seed: int) -> Tuple[str, Dict[str, Any]]:
    """Build real RPTSearchPolicy configs across all variants on CPU and assert ONLY partition changes."""
    from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.mp3d_categories import MP3D_TABLE
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.source import GroundTruthSource
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.entrypoint import method_defaults
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import MP3D_V1
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.run import parser as mp3d_parser
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.policy_factory import build_policy, detector_vocabulary
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.services import llm as llm_service

    class _DryRunVLM:
        def __init__(self, client: Any) -> None:
            self.client = client

        def health(self) -> Dict[str, Any]:
            return {"model": DEFAULT_VLM_MODEL, "digest": "sha256:dry-run-verified"}

    orig_cls = llm_service.VerifiedLLMClient
    llm_service.VerifiedLLMClient = _DryRunVLM  # type: ignore[assignment]
    try:
        mapper = mp3d_label_mapper()
        defaults = method_defaults(MP3D_V1)
        reference_stripped: Optional[Dict[str, Any]] = None
        verified_partitions: Dict[str, str] = {}

        for name in variants:
            cli_args = mp3d_parser().parse_args([
                "--agent", "rpt",
                "--explorer", "frontier",
                "--perception", "ground-truth",
                "--seed", str(seed),
                "--clustering-block", name,
            ])
            source = GroundTruthSource(mapper, MP3D_TABLE, vocabulary=detector_vocabulary("rpt", mapper))
            policy, method_cfg = build_policy(cli_args, mapper, defaults=defaults, ground_truth=source)
            actual_part = policy.settings.frontier_lifecycle.partition
            if actual_part != name:
                raise AssertionError(f"Expected partition {name!r}, got {actual_part!r}")
            verified_partitions[name] = actual_part

            stripped = json.loads(json.dumps(method_cfg))
            for owner in (stripped["frontier_search"]["lifecycle"], stripped["adaptation"]["frontier_lifecycle"]):
                if name == "baseline":
                    if "partition" in owner:
                        raise AssertionError("Baseline frozen config must omit partition key for backward compatibility")
                else:
                    popped = owner.pop("partition", None)
                    if popped != name:
                        raise AssertionError(f"Config recorded partition {popped!r} != {name!r}")
            if reference_stripped is None:
                reference_stripped = stripped
            elif stripped != reference_stripped:
                raise AssertionError(f"ISOLATION VIOLATION: variant {name!r} mutated non-clustering policy config!")

        assert reference_stripped is not None
        return _shared_config_digest(reference_stripped), {
            "variants_verified": list(variants),
            "partitions": verified_partitions,
            "isolation_verified": True,
        }
    finally:
        llm_service.VerifiedLLMClient = orig_cls  # type: ignore[assignment]


def _benchmark_blocks_on_synthetic_map(variants: Sequence[str]) -> Dict[str, Tuple[int, float]]:
    """Run all 8 real clustering blocks on a realistic multi-room synthetic map to measure CPU cluster count & latency."""
    import numpy as np
    from scipy.ndimage import binary_dilation

    grid = np.full((120, 160), 2, dtype=np.int8)  # 2=unknown, 0=free, 1=wall
    grid[20:100, 20:140] = 0
    # Add realistic rooms, doorways, narrow pillars, and interior unknown shadows.
    grid[20:100, 60:62] = 1
    grid[48:58, 60:62] = 0      # doorway 1
    grid[20:100, 100:102] = 1
    grid[70:82, 100:102] = 0    # doorway 2
    grid[30:48, 35:45] = 2      # unknown pocket 1
    grid[65:72, 115:140] = 2    # open unknown corridor shadow
    grid[20:32, 75:95] = 2      # alcove unknown
    grid[88:100, 25:55] = 2     # south unknown opening

    free = grid == 0
    unknown = grid == 2
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    frontier = free & binary_dilation(unknown, structure=cross)

    stats: Dict[str, Tuple[int, float]] = {}
    for name in variants:
        t0 = time.perf_counter()
        groups = list(partition_cells(name, frontier, free, unknown, 0.10))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats[name] = (len(groups), elapsed_ms)
    return stats


def run_dry_run(
    *,
    manifest: Mapping[str, Any],
    output_dir: Path,
    variants: Sequence[str],
    seed: int,
    resume: bool,
) -> int:
    """Execute end-to-end lightweight dry-run validation on CPU without touching heavy GPU VRAM."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Persist a copy of the locked manifest inside the dry-run output root for standalone analysis.
    manifest_copy = output_dir / "locked_500_episodes.json"
    write_json_atomically(manifest_copy, manifest)

    print("[dry-run] 1/4 Auditing policy config isolation across all 8 clustering blocks...", flush=True)
    shared_sha, isolation_info = _verify_policy_isolation_in_process(variants, seed=seed)
    print(f"[dry-run]     PASS: all {len(variants)} variants share identical non-clustering config "
          f"(sha256={shared_sha[:16]})", flush=True)

    print("[dry-run] 2/4 Executing real CPU frontier clustering kernels for all 8 blocks...", flush=True)
    kernel_stats = _benchmark_blocks_on_synthetic_map(variants)
    for name in variants:
        cnt, ms = kernel_stats[name]
        print(f"[dry-run]     {name:<15s}: {cnt:2d} clusters ({ms:.3f} ms)", flush=True)

    # Demonstrate dynamic hardware formula against a simulated RTX 4090 / 64 GiB / i9 target without touching local GPU.
    target_4090 = HardwareSnapshot(
        gpu_name="NVIDIA GeForce RTX 4090 (target profile)",
        vram_total_mib=24576,
        vram_used_mib=12288,
        vram_free_mib=12288,
        ram_total_mib=65536,
        ram_used_mib=10240,
        ram_available_mib=55296,
        cpu_cores=24,
    )
    sizing_preview = compute_optimal_workers(
        target_4090,
        worker_vram_mib=DEFAULT_EST_WORKER_VRAM_MIB,
        worker_ram_mib=DEFAULT_EST_WORKER_RAM_MIB,
    )
    write_json_atomically(output_dir / "dry_run_target_4090_sizing_preview.json", {
        "note": "Dry-run preview of dynamic scaling on an RTX 4090 / 64 GiB / 24-core target; real runs probe hardware live.",
        "target_hardware": asdict(target_4090),
        "sizing": sizing_preview,
        "isolation": isolation_info,
    })

    print(f"[dry-run] 3/4 Writing locked {manifest['total_episodes']}-episode synthetic JSONLs for all 8 variants...", flush=True)
    valid_pairs = {(str(e["scene_id"]), str(e["episode_id"])) for e in manifest["episodes"]}

    for v_idx, name in enumerate(variants):
        block_dir = output_dir / name
        block_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = block_dir / "episodes.jsonl"
        if not resume and jsonl_path.is_file():
            jsonl_path.unlink()

        write_json_atomically(block_dir / "variant_lock.json", {
            "clustering_block": name,
            "manifest_sha256": manifest["manifest_sha256"],
            "shared_config_sha256": shared_sha,
            "seed": int(seed),
            "dry_run": True,
        })

        checkpoint = AtomicEpisodeLog(jsonl_path, valid_pairs=valid_pairs, allow_dry_run=True)
        base_clusters, base_ms = kernel_stats[name]

        # Deterministic synthetic outcomes derived from (episode_id, clustering_block, seed)
        # so the report exercises paired wins, regressions, SPL deltas, failure modes, and CIs.
        for ep in manifest["episodes"]:
            pair = (str(ep["scene_id"]), str(ep["episode_id"]))
            if pair in checkpoint.completed:
                continue
            ep_seed = int(hashlib.sha256(f"{seed}:{ep['episode_id']}".encode()).hexdigest()[:8], 16)
            var_seed = int(hashlib.sha256(f"{seed}:{ep['episode_id']}:{name}".encode()).hexdigest()[:8], 16)
            rng_ep = random.Random(ep_seed)
            rng_var = random.Random(var_seed)

            base_difficulty = rng_ep.random()
            # Small deterministic per-variant perturbation purely to test paired win/loss/McNemar/CI paths.
            shift = ((v_idx % 4) - 1.5) * 0.03 + rng_var.uniform(-0.14, 0.14)
            success = (base_difficulty + shift) > 0.42
            shortest_m = float(ep.get("published_geodesic_m") or rng_ep.uniform(3.0, 14.0))
            if success:
                path_mult = rng_var.uniform(1.15, 2.35)
                path_len = shortest_m * path_mult
                spl = min(1.0, shortest_m / max(shortest_m, path_len))
                soft_spl = min(1.0, spl + rng_var.uniform(0.0, 0.05))
                steps = min(500, max(18, int(path_len / 0.22) + rng_var.randint(4, 25)))
                dtg = round(rng_var.uniform(0.02, 0.095), 4)
                term = "stop_called"
                stop_called = True
            else:
                path_len = rng_var.uniform(4.0, 45.0)
                spl = 0.0
                dtg = round(rng_var.uniform(0.35, 9.5), 4)
                soft_spl = max(0.0, min(0.85, 1.0 - dtg / max(shortest_m, 1.0))) * (shortest_m / max(shortest_m, path_len))
                term = rng_var.choices(["max_steps", "stop_called", "exploration_exhausted"], weights=[0.65, 0.25, 0.10])[0]
                steps = 500 if term == "max_steps" else rng_var.randint(40, 380)
                stop_called = term in ("stop_called", "exploration_exhausted")

            vlm_calls = max(1, int(round((steps / 18.0) * max(0.5, base_clusters / 5.0))) + rng_var.randint(0, 3))
            checkpoint.append({
                "clustering_block": name,
                "scene_id": pair[0],
                "episode_id": pair[1],
                "goal_category": str(ep["goal_category"]),
                "success": success,
                "spl": round(spl, 6),
                "soft_spl": round(soft_spl, 6),
                "num_steps": int(steps),
                "distance_to_goal": dtg,
                "cluster_count": round(max(1.0, float(base_clusters) + rng_var.uniform(-0.8, 0.8)), 4),
                "cluster_count_max": int(base_clusters + 2),
                "frontier_nodes_total": int(max(base_clusters, vlm_calls + 2)),
                "vlm_calls": vlm_calls,
                "clustering_ms": round(max(0.01, base_ms * rng_var.uniform(0.9, 1.1)), 4),
                "clustering_ms_total": round(max(0.01, base_ms * steps), 4),
                "wall_time_sec": round(rng_var.uniform(0.5, 4.5), 4),
                "termination_reason": term,
                "stop_called": stop_called,
                "path_length_m": round(path_len, 4),
                "shortest_path_m": round(shortest_m, 4),
                "revisits_0_5m_cells": rng_var.randint(0, 22),
                "immediate_turn_reversals": rng_var.randint(0, 8),
                "consecutive_same_turns": rng_var.randint(1, 25),
                "no_progress_actions": rng_var.randint(0, 18),
                "agent_error": None,
                "dry_run": True,
            })
        assert len(checkpoint.completed) == int(manifest["total_episodes"])

    print("[dry-run] 4/4 Running comparative analysis suite...", flush=True)
    summary, markdown = analyze_run(output_dir, manifest_path=manifest_copy, n_boot=2000)
    report_path = output_dir / "FINAL_COMPARISON_REPORT.md"
    json_path = output_dir / "comparison_summary.json"
    _write_text_atomically(report_path, markdown)
    _write_text_atomically(json_path, json.dumps(summary, indent=2) + "\n")

    print(f"[dry-run] SUCCESS! Verified all {len(variants)} variants x {manifest['total_episodes']} locked episodes.")
    print(f"[dry-run] Outputs: {output_dir}")
    print(f"[dry-run] Report : {report_path}")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None,
                        help=f"Run root directory (default: {DEFAULT_RUN_DIR}; dry-run defaults to {DEFAULT_RUN_DIR / 'dry_run'})")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH,
                        help=f"Locked 500-episode MP3D manifest JSON (default: {DEFAULT_MANIFEST_PATH})")
    parser.add_argument("--episodes-dir", type=Path, default=None,
                        help="MP3D v1 val episodes dir (auto-detected if omitted)")
    parser.add_argument("--scenes-dir", type=Path, default=None,
                        help="Habitat scene_datasets dir containing mp3d/ (auto-detected if omitted)")
    parser.add_argument("--blocks", nargs="+", choices=PARTITIONS, default=list(PARTITIONS),
                        help="Subset/order of clustering blocks to run (default: baseline + all 7 candidate blocks)")
    parser.add_argument("--workers", type=int, default=None,
                        help="Explicit parallel worker count override (default: dynamic runtime calibration)")
    parser.add_argument("--skip-calibration", action="store_true",
                        help="Size workers from live hardware probe without running the 5-episode calibration pass")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                        help=f"Episodes per scene worker chunk (default: {DEFAULT_CHUNK_SIZE})")
    parser.add_argument("--perception", choices=("service", "ground-truth"), default=DEFAULT_PERCEPTION,
                        help=f"Perception mode shared identically across all 8 variants (default: {DEFAULT_PERCEPTION})")
    parser.add_argument("--vlm-model", default=os.environ.get("LLM_MODEL", DEFAULT_VLM_MODEL),
                        help=f"Ollama VLM model tag (default: {DEFAULT_VLM_MODEL})")
    parser.add_argument("--llm-port", type=int, default=DEFAULT_LLM_PORT,
                        help=f"Dedicated loopback Ollama port (default: {DEFAULT_LLM_PORT})")
    parser.add_argument("--ollama-slots", type=int, default=DEFAULT_OLLAMA_SLOTS,
                        help=f"Ollama OLLAMA_NUM_PARALLEL request slots (default: {DEFAULT_OLLAMA_SLOTS})")
    parser.add_argument("--detector-port", type=int, default=DEFAULT_DETECTOR_PORT,
                        help=f"Loopback MP3D detector port when --perception service (default: {DEFAULT_DETECTOR_PORT})")
    parser.add_argument("--gpu-device", type=int, default=0, help="CUDA GPU index (default: 0)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Fixed RNG seed shared across all 8 variants (default: {DEFAULT_SEED})")
    parser.add_argument("--validate-starts", action="store_true", default=True,
                        help="Validate start geodesics against MP3D publisher values (default: enabled)")
    parser.add_argument("--no-validate-starts", dest="validate_starts", action="store_false",
                        help="Skip start geodesic validation")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True,
                        help="Resume interrupted runs by skipping completed (scene_id, episode_id) pairs (default: on)")
    parser.add_argument("--no-resume", dest="resume", action="store_false",
                        help="Start fresh instead of resuming completed episodes")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate manifest, isolation locks, real CPU kernels, JSONL checkpointing, and report without GPU")
    parser.add_argument("--skip-report", action="store_true",
                        help="Skip automatic FINAL_COMPARISON_REPORT.md generation at the end")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.workers is not None and args.workers < 1:
        raise ValueError(f"--workers must be >= 1, got {args.workers}")

    # Guarantee `baseline` always runs first if included.
    variants = list(dict.fromkeys(args.blocks))
    if "baseline" in variants and variants[0] != "baseline":
        variants.remove("baseline")
        variants.insert(0, "baseline")

    manifest_path = args.manifest.expanduser().resolve()
    manifest = ensure_manifest(
        manifest_path,
        episodes_dir=args.episodes_dir,
        count=DEFAULT_COUNT,
        seed=DEFAULT_MANIFEST_SEED,
        allow_csv_fallback=bool(args.dry_run),
    )
    validate_manifest(manifest, expected_count=DEFAULT_COUNT, expected_scenes=MP3D_V1_VAL_SCENES)

    if args.dry_run:
        dry_out = (args.output.expanduser().resolve() if args.output is not None else (DEFAULT_RUN_DIR / "dry_run"))
        return run_dry_run(
            manifest=manifest,
            output_dir=dry_out,
            variants=variants,
            seed=args.seed,
            resume=args.resume,
        )

    # -- Real benchmark execution (for high-spec RTX 4090 / i9 / 64 GiB compute machine) --
    run_dir = (args.output or DEFAULT_RUN_DIR).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path != (run_dir / "locked_500_episodes.json"):
        write_json_atomically(run_dir / "locked_500_episodes.json", manifest)

    episodes_dir = discover_mp3d_episodes_dir(args.episodes_dir)
    scenes_dir = discover_mp3d_scenes_dir(args.scenes_dir)
    hab_py = discover_interpreter("HAB_PY", [
        Path.home() / "miniconda3/envs/objnav-habitat/bin/python",
        Path.home() / "miniconda3/envs/habitat/bin/python",
    ])
    detect_py: Optional[Path] = None
    if args.perception == "service":
        detect_py = discover_interpreter("DETECT_PY", [
            Path.home() / ".venvs/objnav-detector/bin/python",
            Path.home() / "miniconda3/envs/detector_bench/bin/python",
            hab_py,
        ])

    # Pre-check shared config metadata and lock across all 8 variants.
    shared_meta = build_shared_config_metadata(args)
    shared_sha = _shared_config_digest(shared_meta)
    valid_pairs = {(str(e["scene_id"]), str(e["episode_id"])) for e in manifest["episodes"]}

    services = ServiceManager(
        run_dir=run_dir,
        hab_py=hab_py,
        detect_py=detect_py,
        vlm_model=args.vlm_model,
        llm_port=args.llm_port,
        ollama_slots=args.ollama_slots,
        perception=args.perception,
        detector_port=args.detector_port,
        gpu_device=args.gpu_device,
    )

    try:
        service_env = services.start()
        hw_after_services = probe_hardware(args.gpu_device)
        print(
            f"[hardware] {hw_after_services.gpu_name} | "
            f"VRAM {hw_after_services.vram_used_mib}/{hw_after_services.vram_total_mib} MiB used "
            f"({hw_after_services.vram_free_mib} MiB free after services) | "
            f"RAM {hw_after_services.ram_available_mib}/{hw_after_services.ram_total_mib} MiB avail | "
            f"CPU {hw_after_services.cpu_cores} cores",
            flush=True,
        )

        # Prepare variant directories & checkpoints.
        checkpoints: Dict[str, AtomicEpisodeLog] = {}
        for name in variants:
            block_dir = run_dir / name
            block_dir.mkdir(parents=True, exist_ok=True)
            jsonl_path = block_dir / "episodes.jsonl"
            if not args.resume and jsonl_path.is_file():
                jsonl_path.unlink()
            lock_path = block_dir / "variant_lock.json"
            lock_payload = {
                "clustering_block": name,
                "manifest_sha256": manifest["manifest_sha256"],
                "shared_config_sha256": shared_sha,
                "shared_config": shared_meta,
                "dry_run": False,
            }
            if args.resume and lock_path.is_file():
                prev_lock = json.loads(lock_path.read_text(encoding="utf-8"))
                if prev_lock.get("dry_run"):
                    raise ValueError(f"Refusing to resume real run over dry-run directory: {block_dir}")
                if prev_lock.get("manifest_sha256") != manifest["manifest_sha256"]:
                    raise ValueError(f"Manifest SHA-256 changed for {name}; use a fresh --output")
                if prev_lock.get("shared_config_sha256") != shared_sha:
                    raise ValueError(f"Shared config changed for {name}; keep all non-clustering flags identical on resume")
            else:
                write_json_atomically(lock_path, lock_payload)
            checkpoints[name] = AtomicEpisodeLog(jsonl_path, valid_pairs=valid_pairs, allow_dry_run=False)

        # Dynamic worker calibration.
        if args.workers is not None:
            workers = int(args.workers)
            calibration_record: Dict[str, Any] = {
                "mode": "explicit_override",
                "workers": workers,
                "hardware_after_services": asdict(hw_after_services),
            }
            print(f"[calibration] Explicit worker override: --workers {workers}", flush=True)
        elif args.skip_calibration:
            sizing = compute_optimal_workers(
                hw_after_services,
                worker_vram_mib=DEFAULT_EST_WORKER_VRAM_MIB,
                worker_ram_mib=DEFAULT_EST_WORKER_RAM_MIB,
            )
            workers = int(sizing["workers"])
            calibration_record = {
                "mode": "hardware_formula_only",
                "workers": workers,
                "hardware_after_services": asdict(hw_after_services),
                "sizing": sizing,
            }
            print(f"[calibration] Dynamic hardware formula selected {workers} parallel worker(s): {sizing}", flush=True)
        else:
            cal_block = variants[0]
            cal_ckpt = checkpoints[cal_block]
            first_scene = sorted(manifest["scene_counts"])[0]
            scene_eps = [
                str(e["episode_id"]) for e in manifest["episodes"]
                if str(e["scene_id"]) == first_scene and (first_scene, str(e["episode_id"])) not in cal_ckpt.completed
            ]
            cal_eps = scene_eps[:CALIBRATION_EPISODES]
            if cal_eps:
                print(
                    f"[calibration] Running {len(cal_eps)}-episode footprint probe on `{cal_block}` "
                    f"(scene={first_scene}) to calibrate worker count...",
                    flush=True,
                )
                pre_vram_used = hw_after_services.vram_used_mib
                # Resume may select a different batch; never reuse its predecessor's frozen run.json.
                cal_hash = hashlib.sha256(",".join(cal_eps).encode("utf-8")).hexdigest()[:8]
                cal_tag = f"{first_scene}_calibration_5ep_{cal_hash}"
                cal_res = _run_mp3d_chunk(
                    block_name=cal_block,
                    scene_id=first_scene,
                    chunk_tag=cal_tag,
                    episode_ids=cal_eps,
                    worker_dir=run_dir / cal_block / "workers" / cal_tag,
                    hab_py=hab_py,
                    episodes_dir=episodes_dir,
                    scenes_dir=scenes_dir,
                    service_env=service_env,
                    args=args,
                    checkpoint=cal_ckpt,
                    sample_resources=True,
                )
                measured_vram = max(MIN_WORKER_VRAM_MIB, int(cal_res["peak_vram_used_mib"]) - pre_vram_used)
                measured_ram = max(MIN_WORKER_RAM_MIB, int(cal_res["peak_rss_mib"]))
            else:
                measured_vram = DEFAULT_EST_WORKER_VRAM_MIB
                measured_ram = DEFAULT_EST_WORKER_RAM_MIB

            hw_now = probe_hardware(args.gpu_device)
            sizing = compute_optimal_workers(
                hw_now,
                worker_vram_mib=measured_vram,
                worker_ram_mib=measured_ram,
            )
            workers = int(sizing["workers"])
            calibration_record = {
                "mode": "5_episode_measured_calibration",
                "workers": workers,
                "calibration_episodes": len(cal_eps),
                "measured_worker_vram_mib": measured_vram,
                "measured_worker_ram_mib": measured_ram,
                "hardware_snapshot": asdict(hw_now),
                "sizing": sizing,
            }
            print(
                f"[calibration] Measured per-worker footprint: VRAM~{measured_vram} MiB, RAM~{measured_ram} MiB "
                f"-> selected {workers} parallel worker(s) (by_vram={sizing['by_vram']}, "
                f"by_ram={sizing['by_ram']}, by_cpu={sizing['by_cpu']})",
                flush=True,
            )

        write_json_atomically(run_dir / "runtime_calibration.json", calibration_record)

        # Execute each variant in sequence (baseline first, then all 7 candidates), parallelized across chunks.
        for name in variants:
            ckpt = checkpoints[name]
            done_before = len(ckpt.completed)
            total = int(manifest["total_episodes"])
            if done_before == total:
                print(f"[variant] `{name}` already complete ({done_before}/{total} episodes); skipping.", flush=True)
                continue
            chunks = _build_scene_chunks(manifest["episodes"], set(ckpt.completed), args.chunk_size)
            print(
                f"[variant] Starting `{name}`: {total - done_before}/{total} episodes remaining "
                f"across {len(chunks)} chunks with {workers} parallel worker(s)",
                flush=True,
            )
            t_start = time.monotonic()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {}
                for scene_id, chunk_idx, eids in chunks:
                    chunk_hash = hashlib.sha256(",".join(eids).encode("utf-8")).hexdigest()[:8]
                    tag = f"{scene_id}_chunk{chunk_idx:02d}_{chunk_hash}"
                    fut = pool.submit(
                        _run_mp3d_chunk,
                        block_name=name,
                        scene_id=scene_id,
                        chunk_tag=tag,
                        episode_ids=eids,
                        worker_dir=run_dir / name / "workers" / tag,
                        hab_py=hab_py,
                        episodes_dir=episodes_dir,
                        scenes_dir=scenes_dir,
                        service_env=service_env,
                        args=args,
                        checkpoint=ckpt,
                        sample_resources=False,
                    )
                    futures[fut] = tag
                for fut in as_completed(futures):
                    tag = futures[fut]
                    fut.result()
                    print(
                        f"[variant] `{name}` finished {tag} | progress: {len(ckpt.completed)}/{total}",
                        flush=True,
                    )

            if len(ckpt.completed) != total:
                raise RuntimeError(
                    f"Variant `{name}` ended with {len(ckpt.completed)}/{total} episodes; re-run with --resume."
                )
            elapsed_min = (time.monotonic() - t_start) / 60.0
            print(f"[variant] Completed `{name}` ({total}/{total}) in {elapsed_min:.1f} min.", flush=True)

    finally:
        services.stop()

    if not args.skip_report:
        print("[analysis] Generating FINAL_COMPARISON_REPORT.md...", flush=True)
        summary, markdown = analyze_run(run_dir, manifest_path=run_dir / "locked_500_episodes.json")
        _write_text_atomically(run_dir / "FINAL_COMPARISON_REPORT.md", markdown)
        _write_text_atomically(run_dir / "comparison_summary.json", json.dumps(summary, indent=2) + "\n")
        print(f"[analysis] Report ready: {run_dir / 'FINAL_COMPARISON_REPORT.md'}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



