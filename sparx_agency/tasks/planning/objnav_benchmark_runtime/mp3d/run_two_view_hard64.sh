#!/usr/bin/env bash
# Start or resume only the two-view arm. The two measured reference arms are mounted read-only.
set -euo pipefail
repo="$(cd -- "$(dirname -- "$0")/../../../../.." && pwd)"
episode=
commitment=false
study_profile=()
default_out="$repo/runs/mp3d_two_view_hard64_3b_gpu"
if [[ "${1:-}" == --route-commitment ]]; then
    commitment=true
    default_out="$repo/runs/mp3d_route_commitment_hard64_3b_gpu"
    shift
    if [[ "${1:-}" == --ideal-gt ]]; then
        study_profile=(--ideal-gt)
        default_out="$repo/runs/mp3d_route_commitment_hard64_3b_gpu_ideal_gt"
        shift
    fi
elif [[ "${1:-}" == --debug-frontier-episode ]]; then
    episode="${2:?--debug-frontier-episode needs one published scene/episode ID}"
    default_out="$repo/runs/debug_frontier_clusters"
    shift 2
fi
out="$(realpath -m -- "${1:-$default_out}")"
ref="$(realpath -e -- "${2:-$repo/runs/mp3d_three_view_hard64_3b_gpu_nocache}")"
case "$out/" in "$ref/"*) echo "Output cannot be inside the completed reference" >&2; exit 1;; esac
case "$ref/" in "$out/"*) echo "Output cannot contain the completed reference" >&2; exit 1;; esac
mkdir -p "$out"
exec 9>"$out/launcher.lock"
flock -n 9 || { echo "Study already running: $out" >&2; exit 1; }
cd "$repo"
module=sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired
src="$out/src-candidate"
if [[ "$commitment" == true ]]; then
    module=sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_commitment_study
    CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 .venv/bin/python -m "$module" "$out" --prepare-from "$ref" "${study_profile[@]}"
elif [[ -z "$episode" ]]; then
    CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 .venv/bin/python -m "$module" "$out" --two-view-from "$ref" --prepare-only
else
    # A diagnostic is a separate, one-shot recording, never a resume or another hard-64 arm.
    if [[ -e "$src" || -e "$out/episode" || -e "$out/experiment.json" ]]; then
        echo "Refusing to overwrite an existing diagnostic or benchmark: $out" >&2; exit 1
    fi
    CUDA_VISIBLE_DEVICES='' .venv/bin/python - "$ref" "$out" "$episode" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import save
ref, out, episode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
cohort = (ref/'ids.json').read_bytes()
if episode not in json.loads(cohort):
    raise ValueError(f'not a member of the hard-64 set: {episode}')
save(out/'diagnostic_input.json', dict(episode=episode, git=subprocess.check_output(
    ['git','rev-parse','HEAD'], text=True).strip(), cohort_sha256=hashlib.sha256(cohort).hexdigest(),
    model='qwen2.5vl:3b', seed=17, policy=dict(mode='three_view', view_cap=2)))
save(out/'two_view.json', dict(frontier_lifecycle=dict(mode='three_view', view_cap=2)))
PY
    mkdir "$src"
    git ls-files -z --cached --others --exclude-standard -- sparx_agency |
        rsync -a --from0 --files-from=- "$repo/" "$src/"
fi

owner="$(printf '%s' "$out" | sha256sum | cut -c1-16)"
server=ollama-scene-graph-gpu-np2
renderer="mp3d-cap2-$owner"
endpoint=127.0.0.1:11461
pidfile="/tmp/$renderer.pid"
logfile="/tmp/$renderer.log"
stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
if [[ "$(docker inspect -f '{{.State.Running}}' "$renderer" 2>/dev/null || true)" == true ]]; then
    echo "The existing episode worker is still running: $renderer" >&2; exit 1
fi
if [[ "$(docker inspect -f '{{.State.Running}}' "$server")" != true ]]; then docker start "$server" >/dev/null; fi

stop_owned() {
    docker exec "$server" sh -eu -c '
        f=$1; owner=$2
        test -f "$f" || exit 0
        p=$(cat "$f")
        case "$p" in ""|*[!0-9]*) exit 1;; esac
        if test -d "/proc/$p" && test "$(readlink -f "/proc/$p/exe")" = /usr/bin/ollama &&
            tr "\000" "\n" <"/proc/$p/environ" | grep -Fxq "OBJNAV_CAP2_OWNER=$owner"; then
            kill -TERM "$p"
            for n in 1 2 3 4 5 6 7 8 9 10; do test -d "/proc/$p" || break; sleep 1; done
            test ! -d "/proc/$p"
        fi
        rm -f "$f"' _ "$pidfile" "$owner"
}
stop_owned  # only this output directory's orphaned study server, never the container's primary server
if [[ "$commitment" == false && -z "$episode" && -f "$out/comparison.md" ]]; then echo "Completed comparison: $out/comparison.md"; exit 0; fi
if docker exec -e OLLAMA_HOST="$endpoint" "$server" ollama ps >/dev/null 2>&1; then
    echo "Study port in use by another server" >&2; exit 1
fi
gpu_jobs="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
read -r used free temp < <(nvidia-smi -i 0 --query-gpu=memory.used,memory.free,temperature.gpu --format=csv,noheader,nounits | tr -d ',')
if [[ -n "$gpu_jobs" ]] || (( used > 400 || free < 6500 || temp >= 65 )); then
    echo "GPU is not cool and idle; no model evicted, no benchmark started" >&2; exit 1
fi
cleanup() {
    if [[ "$(docker inspect -f '{{index .Config.Labels "objnav.cap2"}}' "$renderer" 2>/dev/null || true)" == "$owner" ]]; then
        docker stop --timeout 15 "$renderer" >/dev/null
    fi
    stop_owned
    docker cp "$server:$logfile" "$out/vlm-$stamp.log" >/dev/null
}
hab="${HABITAT_ENV:-$HOME/miniconda3/envs/habitat}"
base=nvidia/cuda:12.8.0-base-ubuntu24.04
client=(docker run --init --rm -i --pull=never --network="container:$server" --cpuset-cpus=12,14,16,17 --cpus=4
        --memory=10g --memory-swap=10g --shm-size=256m --cap-drop=ALL --security-opt=no-new-privileges
        --label "objnav.cap2=$owner" --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:rw,size=768m
        -e "HOME=$HOME" -e XDG_CACHE_HOME=/tmp/cache -e MPLCONFIGDIR=/tmp/mpl -e GIT_OPTIONAL_LOCKS=0
        -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e LIBGL_ALWAYS_SOFTWARE=1 -e GALLIUM_DRIVER=llvmpipe
        -e __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json -e LP_NUM_THREADS=2 -e OMP_NUM_THREADS=2
        -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 -e HABITAT_SIM_LOG=quiet -e MAGNUM_LOG=quiet
        -e NO_PROXY=127.0.0.1,localhost -e LLM_NUM_GPU=-1 -e LLM_NUM_BATCH=256 -e LLM_TIMEOUT_S=180
        -e LLM_KEEP_ALIVE=30m -e LLM_EXCLUSIVE=0 -e LLM_SEED=17 -e LLM_TEMPERATURE=0 -e LLM_NUM_CTX=4096
        -e LLM_MAX_TOKENS=32 -e LLM_BACKEND=ollama -e LLM_MODEL=qwen2.5vl:3b -e "LLM_BASE_URL=http://$endpoint"
        -v "$hab:$hab:ro" -v "$HOME/datasets/scene_datasets/mp3d:$HOME/datasets/scene_datasets/mp3d:ro"
        -v "$HOME/datasets/objectnav/mp3d/v1/val:$HOME/datasets/objectnav/mp3d/v1/val:ro"
        -v "$ref:$ref:ro" -v "$out:$out:rw" -v "$out/src-candidate:$out/src-candidate:ro"
        -v /usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:ro -v /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro
        -v /usr/bin/git:/usr/bin/git:ro -v /usr/lib/git-core:/usr/lib/git-core:ro -w "$out/src-candidate" --entrypoint "$hab/bin/python")
if [[ "$commitment" == true ]]; then
    client+=(-v "$out/src-before:$out/src-before:ro")
    if [[ ${#study_profile[@]} == 0 ]]; then
        "${client[@]}" "$base" -m "$module" "$out" --check-detector || {
            echo "Fair hard-64 requires a verified CPU Grounding DINO service on port 18093 in the worker network; no GPU inference started." >&2
            exit 1
        }
    fi
fi
docker exec -d -e OBJNAV_CAP2_OWNER="$owner" -e OLLAMA_HOST="$endpoint" -e OLLAMA_NO_CLOUD=1 \
    -e OLLAMA_NUM_PARALLEL=1 -e OLLAMA_MAX_LOADED_MODELS=1 -e OLLAMA_CONTEXT_LENGTH=4096 -e OLLAMA_KEEP_ALIVE=30m \
    -e OLLAMA_FLASH_ATTENTION=1 -e OLLAMA_KV_CACHE_TYPE=q8_0 -e LLAMA_ARG_MMPROJ_OFFLOAD=1 \
    -e MTMD_BACKEND_DEVICE=CUDA0 -e LLAMA_ARG_CACHE_RAM=0 "$server" sh -eu -c \
    'test ! -e "$1"; echo "$$" > "$1"; exec /usr/bin/ollama serve > "$2" 2>&1' _ "$pidfile" "$logfile"
trap cleanup EXIT
trap 'exit 143' TERM INT
for _ in {1..30}; do
    if docker exec -e OLLAMA_HOST="$endpoint" "$server" ollama list >/dev/null 2>&1; then break; fi
    sleep 1
done
docker exec -e OLLAMA_HOST="$endpoint" "$server" ollama list | grep -F 'qwen2.5vl:3b'
"${client[@]}" "$base" -u - "$out" "$ref" "$stamp" <<'PY'
import sys
from pathlib import Path
import numpy as np
from sparx_agency.core.mapping.topology.llm_client import LLMClient, LLMConfig
from sparx_agency.core.planning.object_search.frontier_views.scoring import ask_frontier, marked_view
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save
root, reference, stamp = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
tag = 'qwen2.5vl:3b'
digest = rt.tag_digest(tag)
if digest != read(reference/'admission.json')['model']['digest']:
    raise ValueError('the served 3B model differs from the completed reference')
client, answers = LLMClient(LLMConfig.from_env(vision=True)), []
for t in range(24):
    size = (96, 128, 3) if t % 4 == 0 else (480, 640, 3)
    window = (24,16,96,80) if t % 4 == 0 else (140,80,460,315)
    panels = [marked_view(np.full(size, (t % 4)*21 + 31*j, np.uint8), window) for j in range(1+t%2)]
    answers.append(ask_frontier(client, 'chair' if t % 4 == 0 else 'table', panels))
model = rt.resident_gpu_model(tag, digest)
save(root/f'gpu_canary-{stamp}.json', dict(gpu=model, server_container='ollama-scene-graph-gpu-np2',
                                          port=rt.PORT, unscored_answers=answers))
print(f'GPU admission: {len(answers)} valid unscored image requests; {model["size_vram"]}/{model["size"]} bytes in VRAM')
PY
for evidence in 'prompt cache is disabled' 'offloaded 37/37 layers to GPU' 'CLIP using CUDA0 backend'; do
    docker exec "$server" grep -F "$evidence" "$logfile" | tail -1
done
if [[ "$commitment" == true ]]; then
    "${client[@]}" --name "$renderer" --cidfile "$out/renderer-$stamp.cid" "$base" -u -m "$module" "$out" >>"$out/study.log" 2>&1
elif [[ -n "$episode" ]]; then
    "${client[@]}" --name "$renderer" --cidfile "$out/renderer-$stamp.cid" "$base" -u -m \
        sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.run --version v1 --split val \
        --episodes-dir "$HOME/datasets/objectnav/mp3d/v1/val" --scenes-dir "$HOME/datasets/scene_datasets" \
        --scenes "${episode%%/*}" --episode-ids "$episode" --output "$out/episode" --seed 17 --agent rpt \
        --policy-config "$out/two_view.json" --perception ground-truth --software-render --validate-starts \
        --record-log-only --record-frontier-clusters >>"$out/diagnostic.log" 2>&1
    cleanup
    trap - EXIT TERM INT
    recordings=("$out"/episode/recordings/*)
    if [[ ${#recordings[@]} != 1 || ! -f "${recordings[0]}/metrics.json" ]]; then
        echo "Expected exactly one completed diagnostic recording" >&2; exit 1
    fi
    (cd "$src" && CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
        "$hab/bin/python" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_cluster_video \
        "${recordings[0]}" --output "$out" --fps 5)
else
    "${client[@]}" --name "$renderer" --cidfile "$out/renderer-$stamp.cid" "$base" -u -m "$module" "$out" \
        --two-view-from "$ref" --gpu-ollama-port 11461 >>"$out/study.log" 2>&1
fi
