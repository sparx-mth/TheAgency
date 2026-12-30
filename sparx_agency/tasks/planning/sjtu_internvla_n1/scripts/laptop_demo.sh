# Sourced by the guarded Hospital demos. Never adopt another run's processes.
demo_configure() {
    [[ -z "${N1_SERVER_CMD:-}" ]] || die "unset N1_SERVER_CMD; the demo must own the verified TRT server"
    [[ -z "${CONFIG_FILE:-}" && "${N1_HOST:-127.0.0.1}" == 127.0.0.1 && "${N1_PORT:-8087}" == 8087 ]] ||
        die "the demo uses the SJTU Hospital binding on loopback:8087"
    [[ "${SJTU_SIM_GPU:-0}" == 0 && "${SKIP_GPU_CHECK:-0}" == 0 ]] || die "do not share the RTX or skip its checks"
    [[ "${START_SIM:-1}" == 1 ]] || die "the demo needs its own Hospital world"
    KILL_STALE_NODES=0
    DEMO_CONTAINER="sjtu_drone_voice_demo_$$"
    DEMO_SERVER_PID="" DEMO_WATCH_PID="" DEMO_OBSERVER_PID="" DEMO_WORLD_PID=""
    RECORD=1 RECORD_SECONDS="${RECORD_SECONDS:-90}"
    # hospital_areas.yaml: office_door (-5,3.6), facing its portal (-2.85,-0.22).
    export SJTU_DRONE_SPAWN="${SJTU_DRONE_SPAWN:--5.0,3.6,0.20,-1.06}"
    if [[ -z "${SJTU_N1_LOG_DIR:-}" || $DEMO == 4090 ]]; then
        local videos="${SJTU_N1_LOG_DIR:-${XDG_VIDEOS_DIR:-$HOME/Videos}/TheAgency}"
        mkdir -p "$videos" || die "cannot create $videos"
        SJTU_N1_LOG_DIR="$(mktemp -d "$videos/hospital_$(date +%Y%m%d_%H%M%S).XXXXXX")" || die "cannot create run directory"
    fi
    N1_PYTHON="${N1_PYTHON:-${HOME}/miniconda3/envs/internnav/bin/python}"
    INTERNNAV_HOME="${INTERNNAV_HOME:-${HOME}/trt/internnav/code}"
    local sm=120
    if [[ $DEMO == 4090 ]]; then
        sm=89
        [[ $RECORD_SECONDS =~ ^[1-9][0-9]*$ ]] || die '4090 recording needs a positive RECORD_SECONDS'
        [[ ${N1_STEPS:-10} == 10 || ${N1_STEPS:-10} == auto ]] || die 'N1_STEPS must be 10 or auto'
        export SJTU_PRESENTATION=4090
        RECORD_OUTPUT="$SJTU_N1_LOG_DIR/flight.mkv"
        BAG_DIR="$SJTU_N1_LOG_DIR/bag"
        say "Recording directory: $SJTU_N1_LOG_DIR (accepted speech will be saved)"
    fi
    N1_ENGINE_DIR="${N1_ENGINE_DIR:-${PKG_DIR}/../vlas/internvla_n1/trt/engines/nvidiageforcertx_sm${sm}}"
    [[ -x "$N1_PYTHON" && -r "$INTERNNAV_HOME/checkpoints/InternVLA-N1-DualVLN/model.safetensors.index.json" ]] ||
        die "missing local InternNav serving interpreter or checkpoint; check N1_PYTHON and INTERNNAV_HOME"
    [[ -s "$N1_ENGINE_DIR/selected.json" ]] || die "no selected TRT plans in $N1_ENGINE_DIR; on 4090 run scripts/prepare_4090.sh"
    trap demo_release EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP
}

demo_check_media() {
    [[ -f /opt/ros/$ROS_DISTRO/setup.bash && -d $SJTU_PROJECT_DIR && -d /tmp/.X11-unix ]] ||
        die 'check ROS_DISTRO, SJTU_PROJECT_DIR and the X display for Gazebo cameras'
    python3 "$SCRIPT_DIR/presentation.py" || die 'check FFmpeg, ffprobe, Pillow/RAQM and DejaVu Sans'
    python3 -c 'import cv2,sys; w=cv2.VideoWriter(sys.argv[1],cv2.VideoWriter_fourcc(*"FFV1"),15,(1920,788)); ok=w.isOpened(); w.release(); sys.exit(not ok)' \
        "$LOG_DIR/probe.mkv" || die 'ROS Python needs OpenCV with FFV1 support'
    [[ $(df -Pk "$LOG_DIR" | awk 'END {print $4}') -gt $((RECORD_SECONDS * 65536 + 1048576)) ]] || die 'insufficient recording space'
}

demo_start_server() {
    local other args=()
    other="$(docker ps --filter 'name=^/sjtu_drone_' --format '{{.Names}}')" || die "Docker is unavailable"
    [[ -z "$other" ]] || die "another SJTU sim is running ($other); not adopting it"
    if [[ $DEMO == 4090 ]]; then
        unset INTERNVLA_N1_4BIT
        args+=(--rtx4090)
        if [[ ${N1_STEPS:-10} == auto ]]; then
            CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONPATH="$REPO_ROOT" "$N1_PYTHON" \
                -m sparx_agency.tasks.planning.vlas.internvla_n1.trt.benchmark.step_count \
                --ckpt "$INTERNNAV_HOME/checkpoints/InternVLA-N1-DualVLN" --engine-dir "$N1_ENGINE_DIR" \
                --scenarios 16 --out "$LOG_DIR/steps.json" || die 'step benchmark failed'
            args+=(--step-report "$LOG_DIR/steps.json")
        fi
        say "starting BF16 S2 + TRT S1 on GPU 0; CPU simulator (logs: $LOG_DIR)"
    else
        export INTERNVLA_N1_4BIT=1
        say "starting NF4 S2 + TRT S1 on GPU 0; rendering will use Intel only (logs: $LOG_DIR)"
    fi
    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        PYTHONUNBUFFERED=1 PYTHONPATH="$REPO_ROOT" "$N1_PYTHON" \
        -m sparx_agency.tasks.planning.vlas.internvla_n1.serve.laptop "${args[@]}" \
        --checkout "$INTERNNAV_HOME" --engine-dir "$N1_ENGINE_DIR" --port "$N1_PORT" \
        > "$LOG_DIR/n1_server.log" 2>&1 &
    DEMO_SERVER_PID=$!
}

demo_watch() {
    while python3 "$SCRIPT_DIR/check_gpu_free.py" --voice-budget "$DEMO-live" --server-pid "$DEMO_SERVER_PID"; do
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


