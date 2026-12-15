#!/usr/bin/env bash
# Run or resume the laptop A/B. No downloads, shared server changes or detector services.
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/../../../../.." && pwd)
cd "$repo"
out=$(realpath -m -- "${1:-$repo/runs/mp3d_micro_frontier_ab50}")
module=sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.micro_frontier_ab
hab=${HABITAT_ENV:-$HOME/miniconda3/envs/habitat}
src="$out/src-candidate"
mkdir -p "$out"
exec 9>"$out/launcher.lock"
flock -n 9 || { echo 'The same run is active.' >&2; exit 1; }
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 "$hab/bin/python" -m "$module" "$out" --prepare-only
if [[ -f "$out/comparison.md" ]]; then
    CUDA_VISIBLE_DEVICES='' "$hab/bin/python" -m "$module" "$out" --report-only
    exit 0
fi

from=${PAIR_OLLAMA_FROM:-ollama-scene-graph-gpu-np2}
image=$(docker inspect --type container -f '{{.Image}}' "$from")
volume=$(docker inspect --type container -f '{{range .Mounts}}{{if and (eq .Destination "/root/.ollama") (eq .Type "volume")}}{{.Name}}{{end}}{{end}}' "$from")
[[ -n "$volume" ]] || { echo 'No named Ollama model volume.' >&2; exit 1; }
base=nvidia/cuda:12.8.0-base-ubuntu24.04
docker image inspect "$base" >/dev/null
jobs=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
read -r used free temp < <(nvidia-smi -i 0 --query-gpu=memory.used,memory.free,temperature.gpu --format=csv,noheader,nounits | tr -d ',')
if [[ -n "$jobs" ]] || (( used > 400 || free < 6500 || temp >= 65 )); then
    echo 'GPU not cool and idle; no model evicted or run started.' >&2
    exit 1
fi

# The service and renderer share a private loopback only. Neither can access the network.
server=$(docker run --rm -d --pull=never --network none --gpus device=0 \
    --mount "type=volume,source=$volume,target=/model-store,readonly" -e OLLAMA_MODELS=/model-store/models \
    -e OLLAMA_HOST=127.0.0.1:11461 -e OLLAMA_NO_CLOUD=1 -e OLLAMA_NOPRUNE=1 -e OLLAMA_NUM_PARALLEL=1 \
    -e OLLAMA_MAX_LOADED_MODELS=1 -e OLLAMA_CONTEXT_LENGTH=4096 -e OLLAMA_KEEP_ALIVE=30m \
    -e OLLAMA_FLASH_ATTENTION=1 -e OLLAMA_KV_CACHE_TYPE=q8_0 -e LLAMA_ARG_MMPROJ_OFFLOAD=1 \
    -e MTMD_BACKEND_DEVICE=CUDA0 -e LLAMA_ARG_CACHE_RAM=0 "$image" serve)
cleanup() {
    if [[ -n "${monitor:-}" ]]; then kill "$monitor" 2>/dev/null || true; fi
    docker logs "$server" >>"$out/ollama.log" 2>&1 || true
    docker stop "$server" >/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for _ in {1..30}; do docker exec "$server" ollama list >/dev/null 2>&1 && break; sleep 1; done
docker exec "$server" ollama list | grep -F 'qwen2.5vl:3b'
nvidia-smi -i 0 --query-gpu=timestamp,memory.total,memory.used,memory.free,temperature.gpu \
    --format=csv,noheader,nounits -l 2 >>"$out/gpu.csv" &
monitor=$!

docker run --rm --init --pull=never --network="container:$server" --cpus=5 --memory=10g --memory-swap=10g \
    --user "$(id -u):$(id -g)" --cap-drop=ALL --security-opt=no-new-privileges --read-only --tmpfs /tmp:rw,size=768m \
    -e HOME="$HOME" -e XDG_CACHE_HOME=/tmp/cache -e MPLCONFIGDIR=/tmp/mpl -e GIT_OPTIONAL_LOCKS=0 \
    -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e LIBGL_ALWAYS_SOFTWARE=1 -e GALLIUM_DRIVER=llvmpipe \
    -e __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json -e LP_NUM_THREADS=3 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e HABITAT_SIM_LOG=quiet -e MAGNUM_LOG=quiet -e OBJNAV_DURABLE_RECORDINGS=1 -e PYTHONHASHSEED=17 \
    -e LLM_NUM_BATCH=256 -e LLM_TIMEOUT_S=180 -e LLM_KEEP_ALIVE=30m -e LLM_EXCLUSIVE=0 \
    -v "$hab:$hab:ro" -v "$HOME/datasets/scene_datasets/mp3d:$HOME/datasets/scene_datasets/mp3d:ro" \
    -v "$HOME/datasets/objectnav/mp3d/v1/val:$HOME/datasets/objectnav/mp3d/v1/val:ro" \
    -v "$out:$out:rw" -v "$src:$src:ro" -v /usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:ro \
    -v /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro -v /usr/bin/git:/usr/bin/git:ro \
    -v /usr/lib/git-core:/usr/lib/git-core:ro -w "$src" --entrypoint "$hab/bin/python" "$base" \
    -u -m "$module" "$out" 2>&1 | tee -a "$out/study.log"
