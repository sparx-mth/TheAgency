#!/usr/bin/env bash
# One house, one frozen set of starts, GT then YOLO. All flags go to the driver.
set -euo pipefail
SCENE_ID="${SCENE_ID:-2azQ1b91cZZ}"
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
python="${HAB_PY:-$HOME/miniconda3/envs/habitat/bin/python}"
if [[ ! -x "$python" && -z "${HAB_PY:-}" ]]; then python="$HOME/miniconda3/envs/objnav-habitat/bin/python"; fi
[[ -x "$python" ]] || { echo 'Set HAB_PY to the Habitat Python interpreter.' >&2; exit 2; }
export HAB_PY="$python" PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" MPLBACKEND=Agg
driver=("$python" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_scene --scene-id "$SCENE_ID" "$@")
for arg in "$@"; do
  case "$arg" in --help|-h|--analyze-only|--prepare-only) exec "${driver[@]}" ;; esac
done
# Do not spend a complete GT arm before discovering that YOLO or the plotter is missing.
export DETECT_PY="${DETECT_PY:-$HOME/.venvs/objnav-detector/bin/python}"
export YOLO_WEIGHTS="${YOLO_WEIGHTS:-${MODELS:-$HOME/models/objnav}/yolov8x-worldv2.pt}"
[[ -x "$DETECT_PY" ]] || { echo "No detector interpreter at $DETECT_PY; set DETECT_PY." >&2; exit 2; }
[[ -f "$YOLO_WEIGHTS" && -s "$YOLO_WEIGHTS" ]] || { echo "No YOLO-World checkpoint at $YOLO_WEIGHTS; set YOLO_WEIGHTS." >&2; exit 2; }
"$python" -c 'import matplotlib.pyplot' || { echo 'Install the benchmark runtime requirements in HAB_PY.' >&2; exit 2; }
"$DETECT_PY" -c 'from ultralytics import YOLOWorld' || { echo 'Install YOLO-World in DETECT_PY.' >&2; exit 2; }
# Affected laptop Ollama builds return empty JSON on repeated images with the default prompt cache.
# Never restart or unload the shared server. Reuse only its local image and read-only model volume.
from="${PAIR_OLLAMA_FROM:-}"
if [[ -z "$from" && -z "${LLM_BASE_URL:-}${OLLAMA_MODE:-}" ]] && command -v docker >/dev/null &&
   docker container inspect ollama-scene-graph-gpu-np2 >/dev/null 2>&1; then from=ollama-scene-graph-gpu-np2; fi
if [[ -z "$from" ]]; then exec "${driver[@]}"; fi
port="${PAIR_OLLAMA_PORT:-11488}"
volume=$(docker inspect --type container -f '{{range .Mounts}}{{if and (eq .Destination "/root/.ollama") (eq .Type "volume")}}{{.Name}}{{end}}{{end}}' "$from")
[[ -n "$volume" ]] || { echo "No named model volume at /root/.ollama on $from; use an external LLM_BASE_URL instead." >&2; exit 2; }
image=$(docker inspect --type container -f '{{.Image}}' "$from")
cid=$(docker run --pull never --rm -d -p "127.0.0.1:$port:11434" \
  --mount "type=volume,source=$volume,target=/model-store,readonly" -e OLLAMA_MODELS=/model-store/models \
  -e CUDA_VISIBLE_DEVICES=-1 -e NVIDIA_VISIBLE_DEVICES=void -e OLLAMA_NUM_PARALLEL=1 -e LLAMA_ARG_CACHE_RAM=0 "$image" serve)
trap 'docker stop "$cid" >/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export LLM_BASE_URL="http://127.0.0.1:$port" OLLAMA_MODE=external GPU_PLAN_LLM=cpu LLM_VRAM_MIB=0
export GPU_PLAN="${GPU_PLAN:-off}" HABITAT_RENDER="${HABITAT_RENDER:-software}"
for _ in {1..30}; do curl -fsS --max-time 2 "$LLM_BASE_URL/api/tags" >/dev/null 2>&1 && break; sleep 1; done
curl -fsS --max-time 2 "$LLM_BASE_URL/api/tags" >/dev/null || { docker logs --tail 12 "$cid" >&2; exit 1; }
echo "Paired study VLM: isolated, one CPU slot at $LLM_BASE_URL (shared service untouched)."
"${driver[@]}"
