# Sourced only by run_sjtu_n1.sh --demo-laptop. Never adopt another run's processes.
demo_configure() {
    [[ -z "${N1_SERVER_CMD:-}" ]] || die "unset N1_SERVER_CMD; --demo-laptop must own the verified TRT server"
    [[ -z "${CONFIG_FILE:-}" && "${N1_HOST:-127.0.0.1}" == 127.0.0.1 && "${N1_PORT:-8087}" == 8087 ]] ||
        die "--demo-laptop uses the SJTU Hospital binding on loopback:8087"
    [[ "${SJTU_SIM_GPU:-0}" == 0 && "${SKIP_GPU_CHECK:-0}" == 0 ]] || die "do not share the RTX or skip its checks"
    [[ "${START_SIM:-1}" == 1 ]] || die "--demo-laptop needs its own Intel-rendered GUI world"
    KILL_STALE_NODES=0
    DEMO_CONTAINER="sjtu_drone_voice_demo_$$"
    DEMO_SERVER_PID="" DEMO_WATCH_PID="" DEMO_OBSERVER_PID="" DEMO_WORLD_PID=""
    RECORD=1 RECORD_SECONDS="${RECORD_SECONDS:-90}"
    # hospital_areas.yaml: office_door (-5,3.6), facing its portal (-2.85,-0.22).
    export SJTU_DRONE_SPAWN="${SJTU_DRONE_SPAWN:--5.0,3.6,0.20,-1.06}"
    if [[ -z "${SJTU_N1_LOG_DIR:-}" ]]; then
        local videos="${XDG_VIDEOS_DIR:-$HOME/Videos}/TheAgency"
        mkdir -p "$videos" || die "cannot create $videos"
        SJTU_N1_LOG_DIR="$(mktemp -d "$videos/hospital_$(date +%Y%m%d_%H%M%S).XXXXXX")" || die "cannot create run directory"
    fi
    N1_PYTHON="${N1_PYTHON:-${HOME}/miniconda3/envs/internnav/bin/python}"
    INTERNNAV_HOME="${INTERNNAV_HOME:-${HOME}/trt/internnav/code}"
    N1_ENGINE_DIR="${N1_ENGINE_DIR:-${PKG_DIR}/../vlas/internvla_n1/trt/engines/nvidiageforcertx_sm120}"
    [[ -x "$N1_PYTHON" && -r "$INTERNNAV_HOME/checkpoints/InternVLA-N1-DualVLN/model.safetensors.index.json" ]] ||
        die "missing local InternNav serving interpreter or checkpoint; check N1_PYTHON and INTERNNAV_HOME"
    [[ -s "$N1_ENGINE_DIR/selected.json" ]] || die "no selected TRT plans in $N1_ENGINE_DIR"
    trap demo_release EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP
}

demo_start_server() {
    local other
    other="$(docker ps --filter 'name=^/sjtu_drone_' --format '{{.Names}}')" || die "Docker is unavailable"
    [[ -z "$other" ]] || die "another SJTU sim is running ($other); not adopting it"
    say "starting NF4 S2 + TRT S1 on GPU 0; rendering will use Intel only (logs: $LOG_DIR)"
    CUDA_VISIBLE_DEVICES=0 INTERNVLA_N1_4BIT=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        PYTHONUNBUFFERED=1 PYTHONPATH="$REPO_ROOT" "$N1_PYTHON" \
        -m sparx_agency.tasks.planning.vlas.internvla_n1.serve.laptop \
        --checkout "$INTERNNAV_HOME" --engine-dir "$N1_ENGINE_DIR" --port "$N1_PORT" \
        > "$LOG_DIR/n1_server.log" 2>&1 &
    DEMO_SERVER_PID=$!
}

demo_watch() {
    while python3 "$SCRIPT_DIR/check_gpu_free.py" --voice-budget laptop-live --server-pid "$DEMO_SERVER_PID"; do
        sleep 2
    done >> "$LOG_DIR/memory.log" 2>&1
    say "memory watchdog stopped the demo: $(tail -n 2 "$LOG_DIR/memory.log")" >&2
    kill -TERM "$$"
}

demo_release() {
    local p
    for p in "$DEMO_WATCH_PID" "$DEMO_OBSERVER_PID"; do
        [[ -z "$p" ]] || kill -TERM "$p" 2>/dev/null || true
    done
    if [[ -n "$DEMO_WORLD_PID" ]]; then
        docker stop -t 3 "$DEMO_CONTAINER" >/dev/null 2>&1 || true
        kill "$DEMO_WORLD_PID" 2>/dev/null || true
    fi
    if [[ -n "$DEMO_SERVER_PID" ]]; then
        kill -TERM "$DEMO_SERVER_PID" 2>/dev/null || true
        for _ in {1..20}; do kill -0 "$DEMO_SERVER_PID" 2>/dev/null || break; sleep 0.25; done
        kill -KILL "$DEMO_SERVER_PID" 2>/dev/null || true
        wait "$DEMO_SERVER_PID" 2>/dev/null || true
    fi
}


