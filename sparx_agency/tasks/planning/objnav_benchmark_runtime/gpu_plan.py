"""GPU placement for the benchmark runtime's three processes: who gets the card, in which order, who falls back to the CPU.

The runtime is three processes on one workstation -- the room/node LLM
(Ollama), the YOLO-World detector service and the Habitat renderer inside
``gibson.run`` -- and one GPU. Measured on the CPU, the LLM is the bottleneck
by an order of magnitude (seconds per room-classifier call, minutes per
node-oracle judgement on a 14B model), the detector next (a 640x480 YOLO-World
X frame is hundreds of milliseconds on four cores), and the renderer last (a
640x480 RGB-D frame is cheap either way). So the card is handed out in that
order, **LLM, then YOLO, then Habitat**, and whatever does not fit in the
VRAM that is left runs on the CPU -- the least bottlenecking component
first, by construction.

One constraint comes before the priorities: a component that *cannot* run on
the CPU in this installation is reserved first, or nothing runs at all. The
conda ``habitat-sim`` headless build renders through EGL on a GPU device;
software rendering (``HABITAT_CPU_RENDER=1``, Mesa's EGL on llvmpipe) is an
experiment the operator opts into, not a default this planner may assume.

The operator may also **pin** a component instead of letting the free VRAM
decide: ``GPU_PLAN_LLM``, ``GPU_PLAN_YOLO``, ``GPU_PLAN_HABITAT`` = ``auto``
(the default), ``gpu`` or ``cpu``. A ``cpu`` pin takes nothing off the budget
(for Habitat it *is* the software-rendering opt-in, and the launcher hides
``/dev/dri`` for it); a ``gpu`` pin is served before every auto-placed
component and, like a GPU-only one, is placed with a warning when its
estimate does not fit. ``GPU_PLAN_LLM=gpu GPU_PLAN_HABITAT=cpu`` is "the LLM
on the card, the renderer on the CPU, YOLO wherever the VRAM left allows".

Every footprint is an explicit, dated estimate (``*_VRAM_MIB`` environment
overrides exist for each) and is written into the plan with the measurement
it was decided on; the plan goes into the run directory and the frozen run
configuration, never into the policy's observations.

A parallel run (``run_benchmark.sh --parallel N``) multiplies two of the
footprints: ``HABITAT_RENDERERS`` renderers each hold a scene on the card,
and every Ollama request slot beyond the first (``OLLAMA_NUM_PARALLEL``)
adds its own KV cache and compute buffers to the LLM's. Both are read from
the environment so the budget is the one the run will actually draw.

```
python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.gibson.gpu_plan            # JSON
python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.gibson.gpu_plan --format env  # shell exports
python -m ...gibson.gpu_plan --replay runs/X/gpu_plan.json --format env   # the recorded plan again, for a resume
```
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from sparx_agency.core.mapping.topology.llm_client import DEFAULT_VISION_MODEL

#: Explicit VRAM estimates (MiB), measured on the development workstation 2026-10-08, the LLM's re-measured 2026-10-22.
#: Ollama: resident Q4 weights x 1.25 -- one request slot's 8k KV cache plus compute buffers for both models, measured
#: 12.6 GB for qwen2.5:3b-instruct + qwen2.5:14b-instruct (1.21 x their 10.4 GB of weights) on the 4090 with the server's
#: default context at 8192. The earlier 1.35 silently included the 3B loaded at the model's own 32k context, which the
#: launcher's OLLAMA_CONTEXT_LENGTH=8192 default now prevents. The manifests give the weights.
LLM_OVERHEAD_FACTOR = 1.25
#: Each Ollama request slot beyond the first (OLLAMA_NUM_PARALLEL) adds its own 8k KV cache and compute buffers:
#: measured 2026-10-22 on the 4090 as 1.7 GB per slot for qwen2.5:14b-instruct and 0.44 GB for qwen2.5:3b-instruct
#: with OLLAMA_CONTEXT_LENGTH=8192 -- about 0.21 of the Q4 weights either way.
LLM_SLOT_FACTOR = 0.21
# Conservative cold-start estimates for the default Q4_K_M tag, not measured peak VRAM.
# Use the manifest's actual weight size once pulled. The vision encoder also needs image-prefill scratch.
VLM_WEIGHT_ESTIMATE_MIB = 6144
VLM_VISION_WORKSPACE_MIB = 1536
YOLO_WORLD_X_MIB = 2048          # YOLO-World X-v2 + CLIP ViT-B/32 text encoder, 640x480 inference, fp32
HABITAT_RENDER_MIB = 1536        # habitat-sim 0.2.4 headless, one agent, 640x480 RGB-D (observed 1.3 GB)
DEFAULT_RESERVE_MIB = 512        # the display / driver headroom the ``gibson.run`` GPU gate also keeps
PARTIAL_FRACTION = 0.5           # an LLM whose estimate fits at least this far is offloaded partially, not pushed to the CPU

#: What an operator may pin a component to (``GPU_PLAN_<COMPONENT>``); ``auto`` leaves it to the free VRAM.
PINS = ("auto", "gpu", "cpu")
COMPONENT_NAMES = ("llm", "yolo", "habitat")
PLAN_VARIABLES = {
    "OBJNAV_LLM_DEVICE": "cpu|gpu|gpu-partial", "OBJNAV_YOLO_DEVICE": "cpu|gpu", "OBJNAV_HABITAT_DEVICE": "cpu|gpu",
    "OLLAMA_CUDA_VISIBLE_DEVICES": "-1|[0-9]+", "LLM_NUM_GPU": "-1|0|",
    "DETECTOR_DEVICE": "cpu|cuda:0", "DETECTOR_CUDA_VISIBLE_DEVICES": "[0-9]*",
    "HABITAT_GPU_DEVICE": "[0-9]+", "HABITAT_SOFTWARE_RENDER": "[01]", "ALLOW_SHARED_GPU": "[01]",
}


@dataclass(frozen=True)
class Component:
    """One process competing for the card."""
    name: str
    priority: int                 # 1 is served first
    need_mib: int
    cpu_capable: bool
    partial: bool = False         # may split layers between GPU and CPU (Ollama)
    note: str = ""
    pin: str = "auto"             # "auto": the budget decides; "gpu" / "cpu": the operator did (GPU_PLAN_<NAME>)

    def __post_init__(self):
        if self.pin not in PINS:
            raise ValueError("%s: GPU_PLAN_%s must be one of %s, got %r"
                             % (self.name, self.name.upper(), "/".join(PINS), self.pin))
        if self.pin == "cpu" and not self.cpu_capable:
            raise ValueError("%s is pinned to the CPU but cannot run there" % self.name)


@dataclass
class Placement:
    component: str
    device: str                   # "gpu", "gpu-partial" or "cpu"
    need_mib: int
    granted_mib: int
    reason: str


@dataclass
class GpuPlan:
    gpu_index: int
    gpu_name: str
    total_mib: int
    used_mib: int
    reserve_mib: int
    free_mib: int
    placements: List[Placement] = field(default_factory=list)
    shared: bool = False          # more than one of ours on the card: ``gibson.run`` needs --allow-shared-gpu
    warnings: List[str] = field(default_factory=list)
    pins: Dict[str, str] = field(default_factory=dict)   # the operator's word per component, for the record

    def placement(self, name: str) -> Placement:
        for item in self.placements:
            if item.component == name:
                return item
        raise KeyError(name)

    def environment(self) -> Dict[str, str]:
        """The variables the launch scripts read to start each process on its device."""
        llm, yolo, habitat = (self.placement(n) for n in ("llm", "yolo", "habitat"))
        gpu = str(self.gpu_index)
        env = {"OBJNAV_LLM_DEVICE": llm.device, "OBJNAV_YOLO_DEVICE": yolo.device, "OBJNAV_HABITAT_DEVICE": habitat.device,
               # `ollama serve`: the card or none; per request, every layer or none (Ollama splits a partial load itself).
               "OLLAMA_CUDA_VISIBLE_DEVICES": gpu if llm.device != "cpu" else "-1",
               "LLM_NUM_GPU": "0" if llm.device == "cpu" else ("-1" if llm.device == "gpu" else ""),
               "DETECTOR_DEVICE": "cuda:0" if yolo.device == "gpu" else "cpu",
               "DETECTOR_CUDA_VISIBLE_DEVICES": gpu if yolo.device == "gpu" else "",
               "HABITAT_GPU_DEVICE": gpu,
               "HABITAT_SOFTWARE_RENDER": "1" if habitat.device == "cpu" else "0",
               "ALLOW_SHARED_GPU": "1" if self.shared else "0"}
        return env


def nvidia_smi_memory(gpu_index: int = 0, run: Callable[[Sequence[str]], str] = None) -> Tuple[str, int, int]:
    """``(name, total MiB, used MiB)`` of one GPU from nvidia-smi; raises when the tool or the card is missing."""
    command = ["nvidia-smi", "--id=%d" % gpu_index, "--query-gpu=name,memory.total,memory.used",
               "--format=csv,noheader,nounits"]
    text = (run or _run)(command)
    parts = [part.strip() for part in text.strip().splitlines()[0].split(",")]
    if len(parts) != 3:
        raise RuntimeError("Unexpected nvidia-smi output: %r" % text)
    return parts[0], int(float(parts[1])), int(float(parts[2]))


def _run(command: Sequence[str]) -> str:
    return subprocess.run(list(command), capture_output=True, text=True, check=True).stdout


def ollama_model_mib(models_dir: Path, name: str) -> Optional[int]:
    """Resident size of one pulled Ollama model from its manifest (sum of layer sizes), or None when not pulled."""
    repo, _, tag = name.partition(":")
    tag = tag or "latest"
    base = Path(models_dir).expanduser() / "manifests"
    if not base.is_dir():
        return None
    candidates = [base / "registry.ollama.ai" / "library" / repo / tag]
    candidates += [path for path in base.glob("*/*/%s/%s" % (repo, tag))]
    for path in candidates:
        if path.is_file():
            try:
                manifest = json.loads(path.read_text())
                return int(round(sum(int(layer["size"]) for layer in manifest["layers"]) / 2 ** 20))
            except (ValueError, KeyError, TypeError):
                return None
    return None


def llm_need_mib(models: Sequence[str], models_dir: Path, override: Optional[int] = None,
                 parallel: int = 1) -> Tuple[int, str]:
    """The LLM's VRAM estimate: both resident models' weights x the overhead factor, or the explicit override.

    Args:
        parallel: Ollama request slots (``OLLAMA_NUM_PARALLEL``); each slot
            beyond the first adds :data:`LLM_SLOT_FACTOR` of the weights.
    """
    if type(parallel) is not int or parallel < 1:
        raise ValueError("OLLAMA_NUM_PARALLEL must be a positive integer, got %r" % (parallel,))
    if override is not None:
        return int(override), "LLM_VRAM_MIB override"
    sizes = {name: ollama_model_mib(models_dir, name) for name in dict.fromkeys(models)}
    estimated = DEFAULT_VISION_MODEL in sizes and sizes[DEFAULT_VISION_MODEL] is None
    if estimated:
        sizes[DEFAULT_VISION_MODEL] = VLM_WEIGHT_ESTIMATE_MIB
    missing = [name for name, size in sizes.items() if size is None]
    if missing:
        raise RuntimeError("No Ollama manifest for %s under %s; pull the model or set LLM_VRAM_MIB"
                           % (", ".join(missing), models_dir))
    weights = sum(sizes.values())
    factor = LLM_OVERHEAD_FACTOR + LLM_SLOT_FACTOR * (parallel - 1)
    slots = "" if parallel == 1 else ", %d request slots" % parallel
    need = int(round(weights * factor))
    note = "%s weights %d MiB x %.2f%s" % (" + ".join("%s %d" % item for item in sizes.items()), weights, factor, slots)
    if DEFAULT_VISION_MODEL in sizes:
        need += VLM_VISION_WORKSPACE_MIB
        note += " + %d MiB vision workspace%s" % (VLM_VISION_WORKSPACE_MIB, " (estimated weights before pull)" if estimated else "")
    return need, note


def components(llm_mib: int, llm_note: str, yolo_mib: int = YOLO_WORLD_X_MIB, habitat_mib: int = HABITAT_RENDER_MIB,
               habitat_cpu_render: bool = False, pins: Optional[Dict[str, str]] = None,
               habitat_count: int = 1, rednet_mib: Optional[int] = None) -> Tuple[Component, ...]:
    """The three processes; ``pins`` maps a component name to ``auto`` / ``gpu`` / ``cpu`` (``GPU_PLAN_<NAME>``).

    Pinning Habitat to the CPU is the software-rendering opt-in itself, so it
    needs no ``HABITAT_CPU_RENDER=1`` beside it. ``habitat_count`` renderers
    (one per parallel shard) each take ``habitat_mib``.
    """
    pins = dict(pins or {})
    unknown = sorted(set(pins) - set(COMPONENT_NAMES))
    if unknown:
        raise ValueError("No such component to pin: %s (known: %s)" % (", ".join(unknown), ", ".join(COMPONENT_NAMES)))
    if type(habitat_count) is not int or habitat_count < 1:
        raise ValueError("HABITAT_RENDERERS must be a positive integer, got %r" % (habitat_count,))
    habitat_pin = pins.get("habitat", "auto")
    renderers = "" if habitat_count == 1 else "%d renderers x %d MiB; " % (habitat_count, habitat_mib)
    parts = (Component("llm", 1, llm_mib, cpu_capable=True, partial=True, note=llm_note, pin=pins.get("llm", "auto")),
            Component("yolo", 2, yolo_mib, cpu_capable=True, note="YOLO-World X-v2 + CLIP text encoder, 640x480",
                      pin=pins.get("yolo", "auto")),
            Component("habitat", 3, habitat_mib * habitat_count, cpu_capable=habitat_cpu_render or habitat_pin == "cpu",
                      pin=habitat_pin,
                      note=renderers + "habitat-sim headless EGL renderer; CPU only with HABITAT_CPU_RENDER=1 or "
                           "GPU_PLAN_HABITAT=cpu (software EGL on Mesa llvmpipe)"))
    if rednet_mib is not None:
        if type(rednet_mib) is not int or rednet_mib < 0:
            raise ValueError("invalid RedNet reservation")
        parts += (Component("rednet", 4, rednet_mib, cpu_capable=True, pin="gpu" if rednet_mib else "cpu",
                            note="shared RedNet service including optional scene model"),)
    return parts


def check_rednet(record, device, consent, reservation=None):
    placements = [p for p in record.get("placements", ()) if p["component"] == "rednet"]
    if device is None and not placements:
        return
    if device is None or len(placements) != 1:
        raise ValueError("RedNet treatment does not match GPU plan")
    part = placements[0]
    if device == "cpu":
        if part["device"] != "cpu" or part["granted_mib"] != 0:
            raise ValueError("RedNet CPU placement differs from recorded plan")
        return
    if (not consent or device != "cuda:%s" % record.get("gpu_index") or part["device"] != "gpu"
            or not 0 < part["need_mib"] <= part["granted_mib"]
            or reservation is not None and part["need_mib"] != reservation):
        raise ValueError("RedNet CUDA requires explicit consent, device and a matching full VRAM reservation")


def plan(parts: Sequence[Component], gpu_index: int, gpu_name: str, total_mib: int, used_mib: int,
         reserve_mib: int = DEFAULT_RESERVE_MIB) -> GpuPlan:
    """Hand out the free VRAM: pinned-to-GPU and GPU-only components first (they have no alternative), then by priority.

    A component that fits takes its estimate off the budget; one that does
    not goes to the CPU -- except an LLM whose estimate fits at least
    ``PARTIAL_FRACTION`` of the way, which is loaded partially (Ollama
    splits layers between the card and the CPU itself) and takes the rest of
    the budget. A component pinned to the CPU never enters the budget; one
    pinned to the GPU is placed there even when it does not fit, with a
    warning, as a GPU-only component is.
    """
    free = max(0, int(total_mib) - int(used_mib) - int(reserve_mib))
    result = GpuPlan(gpu_index, gpu_name, int(total_mib), int(used_mib), int(reserve_mib), free,
                     pins={part.name: part.pin for part in parts})
    budget = free
    order = sorted(parts, key=lambda c: (c.pin != "gpu", c.cpu_capable, c.priority))
    on_gpu = 0
    for part in order:
        pinned = " -- pinned (GPU_PLAN_%s=%s)" % (part.name.upper(), part.pin) if part.pin != "auto" else ""
        if part.pin == "cpu":
            result.placements.append(Placement(part.name, "cpu", part.need_mib, 0,
                                               "on the CPU by the operator's word%s; takes nothing off the budget" % pinned))
        elif part.need_mib <= budget:
            result.placements.append(Placement(part.name, "gpu", part.need_mib, part.need_mib,
                                               "fits: %d MiB of %d left (%s)%s" % (part.need_mib, budget, part.note, pinned)))
            budget -= part.need_mib
            on_gpu += 1
        elif part.partial and budget >= PARTIAL_FRACTION * part.need_mib:
            result.placements.append(Placement(part.name, "gpu-partial", part.need_mib, budget,
                                               "partial: %d MiB of the %d MiB estimate fit; Ollama keeps the rest on the CPU%s"
                                               % (budget, part.need_mib, pinned)))
            budget = 0
            on_gpu += 1
        elif part.cpu_capable and part.pin != "gpu":
            result.placements.append(Placement(part.name, "cpu", part.need_mib, 0,
                                               "offloaded: needs %d MiB, %d MiB left" % (part.need_mib, budget)))
        else:
            kind = "pinned to the GPU" if part.pin == "gpu" else "GPU-only component"
            result.placements.append(Placement(part.name, "gpu", part.need_mib, max(0, budget),
                                               "%s placed with %d MiB left; expect allocation failure%s"
                                               % (kind, budget, pinned)))
            result.warnings.append("%s needs %d MiB but only %d MiB is free: stop whatever holds the card, %s"
                                   % (part.name, part.need_mib, budget,
                                      "or unpin it (GPU_PLAN_%s=auto)" % part.name.upper() if part.pin == "gpu"
                                      else "or raise the reserve on another machine"))
            budget = 0
            on_gpu += 1
    result.placements.sort(key=lambda item: [c.name for c in parts].index(item.component))
    result.shared = on_gpu > 1 or int(used_mib) > reserve_mib
    for item in result.placements:
        if item.component == "habitat" and item.device == "cpu":
            result.warnings.append("habitat on the CPU is software EGL rendering on Mesa llvmpipe: ~30 ms a 640x480 frame and "
                                   "~1.3 GB of RAM per simulator (measured 2026-10-12); the launcher must hide /dev/dri from "
                                   "the run (run_benchmark.sh HABITAT_RENDER=software does), or Mesa's device 0 is whatever "
                                   "hardware it finds first")
    return result


def pins_from_environment(env: Dict[str, str]) -> Dict[str, str]:
    """``GPU_PLAN_LLM`` / ``GPU_PLAN_YOLO`` / ``GPU_PLAN_HABITAT`` as a name -> pin mapping (``auto`` when unset)."""
    return {name: (env.get("GPU_PLAN_%s" % name.upper(), "auto").strip().lower() or "auto") for name in COMPONENT_NAMES}


def plan_from_environment(gpu_index: int = 0, run: Callable[[Sequence[str]], str] = None,
                          env: Optional[Dict[str, str]] = None) -> GpuPlan:
    """The plan for this machine, from nvidia-smi and the ``LLM_*`` / ``*_VRAM_MIB`` / ``GPU_PLAN_*`` environment.

    ``OLLAMA_NUM_PARALLEL`` (request slots) and ``HABITAT_RENDERERS`` (one
    per parallel shard) scale the LLM's and the renderer's footprints.
    """
    env = os.environ if env is None else env
    name, total, used = nvidia_smi_memory(gpu_index, run)
    models = ([env.get("LLM_MODEL", "qwen2.5:3b-instruct"), env.get("LLM_REASONING_MODEL", "qwen2.5:3b-instruct")]
              if env.get("OBJNAV_AGENT_VARIANT") == "rpt_room_llm" else [env.get("LLM_MODEL", DEFAULT_VISION_MODEL)])
    models_dir = Path(env.get("OLLAMA_MODELS_DIR", env.get("OLLAMA_MODELS", "~/models/objnav/ollama")))
    override = env.get("LLM_VRAM_MIB")
    llm_mib, note = llm_need_mib(models, models_dir, int(override) if override else None,
                                 int(env.get("OLLAMA_NUM_PARALLEL", "1") or 1))
    servers = int(env.get("OBJNAV_VLM_SERVERS", "1"))
    if servers < 1:
        raise ValueError("OBJNAV_VLM_SERVERS must be positive")
    if servers > 1 and not override:
        llm_mib, note = llm_mib * servers, "%d model servers x (%s)" % (servers, note)
    rednet = env.get("REDNET_DEVICE", "cpu") if env.get("OBJNAV_REDNET") == "1" else None
    reservation = 0 if rednet == "cpu" else int(env.get("REDNET_VRAM_MIB", 0)) if rednet else None
    parts = components(llm_mib, note, int(env.get("YOLO_VRAM_MIB", YOLO_WORLD_X_MIB)),
                       int(env.get("HABITAT_VRAM_MIB", HABITAT_RENDER_MIB)),
                       env.get("HABITAT_CPU_RENDER", "0") == "1", pins_from_environment(env),
                       int(env.get("HABITAT_RENDERERS", "1") or 1), rednet_mib=reservation)
    result = plan(parts, gpu_index, name, total, used, int(env.get("GPU_RESERVE_MIB", DEFAULT_RESERVE_MIB)))
    check_rednet(asdict(result), rednet, env.get("ALLOW_SHARED_GPU") == "1", reservation)
    return result


def replay_environment(path: Path, env=None) -> Dict[str, str]:
    """The ``environment`` a recorded plan (``gpu_plan.json``) emitted, so a resume starts its services on the same devices.

    Raises:
        RuntimeError: The file is missing, is not a plan, or holds no environment.
    """
    try:
        record = json.loads(Path(path).read_text())
        environment = record["environment"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("%s is not a recorded GPU plan with an environment: %s" % (path, exc))
    if not isinstance(environment, dict) or set(environment) != set(PLAN_VARIABLES):
        raise RuntimeError("%s does not contain the expected GPU environment variables" % path)
    env = os.environ if env is None else env
    device = env.get("REDNET_DEVICE", "cpu") if env.get("OBJNAV_REDNET") == "1" else None
    check_rednet(record, device, env.get("ALLOW_SHARED_GPU") == "1", int(env.get("REDNET_VRAM_MIB", 0)))
    for key, pattern in PLAN_VARIABLES.items():
        value = environment[key]
        if not isinstance(value, str) or re.fullmatch(pattern, value) is None:
            raise RuntimeError("%s records an invalid GPU environment value for %s" % (path, key))
    return environment


def render_env(result: GpuPlan) -> str:
    return render_environment(result.environment())


def render_environment(environment: Dict[str, str]) -> str:
    return "\n".join("export %s=%s" % (key, _quote(value)) for key, value in environment.items()) + "\n"


def _quote(value: str) -> str:
    return "'" + str(value).replace("'", "'\\''") + "'"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpu-device", type=int, default=int(os.environ.get("GPU_DEVICE", "0")))
    parser.add_argument("--format", choices=("json", "env", "assignments"), default="json")
    parser.add_argument("--write", type=Path, help="Also write the plan as JSON to this path")
    parser.add_argument("--replay", type=Path, metavar="GPU_PLAN_JSON",
                        help="Do not plan: re-emit the plan this run recorded, so a resume's services start on the "
                             "devices the frozen configuration holds (--write copies it when the path differs)")
    args = parser.parse_args(argv)
    if args.replay:
        environment = replay_environment(args.replay)
        if args.write and args.write.resolve() != args.replay.resolve():
            args.write.parent.mkdir(parents=True, exist_ok=True)
            args.write.write_text(args.replay.read_text())
        record = environment
    else:
        result = plan_from_environment(args.gpu_device)
        environment = result.environment()
        record = dict(asdict(result), environment=environment)
        if args.write:
            args.write.parent.mkdir(parents=True, exist_ok=True)
            args.write.write_text(json.dumps(record, indent=2) + "\n")
    if args.format == "assignments":
        print("\n".join("%s=%s" % (key, environment[key]) for key in PLAN_VARIABLES))
    elif args.format == "env":
        print(render_environment(environment), end="")
    else:
        print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
