# Sourced by benchmark_services.sh. These functions only configure services; they never start one.
objnav_services_defaults() {
  HAB_PY="${HAB_PY:-$HOME/miniconda3/envs/habitat/bin/python}"
  DETECT_PY="${DETECT_PY:-$HOME/.venvs/objnav-detector/bin/python}"
  DATA="${DATA:-$HOME/datasets}" MODELS="${MODELS:-$HOME/models/objnav}"
  YOLO_WEIGHTS="${YOLO_WEIGHTS:-$MODELS/yolov8x-worldv2.pt}"
  DETECTOR_BACKEND="${DETECTOR_BACKEND:-yolo_world}" DETECTOR_CONF="${DETECTOR_CONF:-0.05}"
  DETECTOR_MODEL="${DETECTOR_MODEL:-}" DFINE_MODEL="${DFINE_MODEL:-}" DFINE_CONF="${DFINE_CONF:-}"
  OPEN_BACKEND="${OPEN_BACKEND:-grounding_dino}" OPEN_MODEL="${OPEN_MODEL:-}"
  DETECTOR_HOST="${DETECTOR_HOST:-127.0.0.1}" DETECTOR_PORT="${DETECTOR_PORT:-18095}"
  DETECTOR_THREADS="${DETECTOR_THREADS:-4}"
  SEGMENTATION="${SEGMENTATION:-0}" PERCEPTION="${PERCEPTION:-service}"
  GT_MIN_PIXELS="${GT_MIN_PIXELS:-}" GT_ON_OBJECT_M="${GT_ON_OBJECT_M:-}"
  SAM_WEIGHTS="${SAM_WEIGHTS:-$MODELS/mobile_sam.pt}" SEGMENTER_PORT="${SEGMENTER_PORT:-18096}"
  SEGMENTER_DEVICE="${SEGMENTER_DEVICE:-cpu}" SEGMENTER_THREADS="${SEGMENTER_THREADS:-4}"
  OBJNAV_REDNET=0 REDNET_FLAGS=()
  # docker/native can start a missing server; external only checks an existing one.
  OLLAMA_MODE="${OLLAMA_MODE:-native}" OLLAMA_MODELS_DIR="${OLLAMA_MODELS_DIR:-$MODELS/ollama}"
  OLLAMA_CONTAINER="${OLLAMA_CONTAINER:-ollama-scene-graph}"
  export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}"
  HABITAT_RENDERERS="${HABITAT_RENDERERS:-1}" GPU_PLAN_REPLAY="${GPU_PLAN_REPLAY:-}"
  export LLM_BACKEND="${LLM_BACKEND:-ollama}" LLM_BASE_URL="${LLM_BASE_URL:-http://127.0.0.1:11434}"
  export LLM_TIMEOUT_S="${LLM_TIMEOUT_S:-120}" LLM_SEED="${LLM_SEED:-17}" LLM_TEMPERATURE="${LLM_TEMPERATURE:-0}"
  export LLM_KEEP_ALIVE="${LLM_KEEP_ALIVE:-30m}" GPU_RESERVE_MIB="${GPU_RESERVE_MIB:-2048}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" HABITAT_SIM_LOG="${HABITAT_SIM_LOG:-quiet}" MAGNUM_LOG="${MAGNUM_LOG:-quiet}"
  SEED="${SEED:-17}" GPU_DEVICE="${GPU_DEVICE:-0}" ALLOW_SHARED_GPU="${ALLOW_SHARED_GPU:-0}"
  GPU_PLAN="${GPU_PLAN:-auto}" HABITAT_RENDER="${HABITAT_RENDER:-gpu}"
  CLIP_WEIGHTS="${CLIP_WEIGHTS:-$MODELS/clip/ViT-B-32.pt}" RUNS_ROOT="${RUNS_ROOT:-$REPO/runs}"
}

objnav_rednet_defaults() {
  export OBJNAV_REDNET=1 REDNET_DEVICE="${REDNET_DEVICE:-cpu}" ALLOW_SHARED_GPU
  export REDNET_PY="${REDNET_PY:-${ASCENT_PY:-$MODELS/native-vision/env-ascent/bin/python}}"
  REDNET_PORT="${REDNET_PORT:-18117}" REDNET_THREADS="${REDNET_THREADS:-4}"
  REDNET_URL="${REDNET_URL:-http://127.0.0.1:$REDNET_PORT}"
  [[ "$REDNET_URL" =~ ^https?://[^@?#]+$ ]] || die "RedNet URL must not include credentials, query or fragment"
  REDNET_RECEIPT="${REDNET_RECEIPT:-$MODELS/native-vision/rednet_semmap_mp3d_40.source.json}"
  REDNET_TIMEOUT_S="${REDNET_TIMEOUT_S:-30}"
  [[ -f "$REDNET_RECEIPT" ]] || die "missing approved RedNet receipt: $REDNET_RECEIPT"
  if [[ "$REDNET_DEVICE" != cpu ]]; then
    [[ "$GPU_PLAN" == auto && "$ALLOW_SHARED_GPU" == 1 && "$REDNET_DEVICE" == "cuda:$GPU_DEVICE" &&
       "${REDNET_VRAM_MIB:-}" =~ ^[1-9][0-9]*$ ]] || die "RedNet CUDA needs an explicit placement, consent and REDNET_VRAM_MIB"
    export REDNET_VRAM_MIB
  fi
  REDNET_FLAGS=(--rednet-url "$REDNET_URL" --rednet-receipt "$REDNET_RECEIPT" --rednet-timeout-s "$REDNET_TIMEOUT_S"
                --rednet-device "$REDNET_DEVICE")
  if [[ "$REDNET_PRIORS" != none ]]; then
    REDNET_FLAGS+=(--ascent-priors-dir "${ASCENT_PRIORS_DIR:-$MODELS/native-vision/ascent/statistic_priors}")
  fi
}

objnav_model_defaults() {
  # --agent has been parsed. Do not leak a visual model, JSON cap or KV dtype into the room comparison.
  export OBJNAV_AGENT_VARIANT="$AGENT"
  if [[ "$AGENT" == rpt_room_llm ]]; then
    export LLM_MODEL="${LLM_MODEL:-qwen2.5:3b-instruct}" LLM_REASONING_MODEL="${LLM_REASONING_MODEL:-qwen2.5:3b-instruct}"
    export LLM_MAX_TOKENS="${LLM_MAX_TOKENS:-768}" LLM_REASONING_MAX_TOKENS="${LLM_REASONING_MAX_TOKENS:-1536}"
    export LLM_REASONING_TIMEOUT_S="${LLM_REASONING_TIMEOUT_S:-900}" LLM_REASONING_NUM_CTX="${LLM_REASONING_NUM_CTX:-8192}"
    export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-8192}" OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-2}"
  else
    export LLM_MODEL="${LLM_MODEL:-qwen2.5vl:7b}" LLM_MAX_TOKENS="${LLM_MAX_TOKENS:-32}"
    export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-1}"
    export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}" OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
    export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-${LLM_NUM_CTX:-4096}}"
    export LLM_NUM_CTX="${LLM_NUM_CTX:-$OLLAMA_CONTEXT_LENGTH}" LLM_NUM_BATCH="${LLM_NUM_BATCH:-256}"
  fi
}

objnav_detector_args() {
  DETECTOR_ARGS=(--backend "$DETECTOR_BACKEND" --device "$DETECTOR_DEVICE" --host "$DETECTOR_HOST"
                 --port "$DETECTOR_PORT" --conf "$DETECTOR_CONF" --torch-threads "$DETECTOR_THREADS" --classes "$VOCAB")
  case "$DETECTOR_BACKEND" in
    yolo_world)
      DETECTOR_ARGS+=(--model "$YOLO_WEIGHTS")
      if [[ -f "$CLIP_WEIGHTS" ]]; then DETECTOR_ARGS+=(--clip-model "$CLIP_WEIGHTS"); fi ;;
    closed_open|ascent)
      [[ -n "$DFINE_MODEL" ]] || die "DETECTOR_BACKEND=$DETECTOR_BACKEND requires DFINE_MODEL"
      DETECTOR_ARGS+=(--dfine-model "$DFINE_MODEL" --open-backend "$OPEN_BACKEND")
      if [[ -n "$DFINE_CONF" ]]; then DETECTOR_ARGS+=(--dfine-conf "$DFINE_CONF"); fi
      if [[ -n "$OPEN_MODEL" ]]; then
        DETECTOR_ARGS+=(--model "$OPEN_MODEL")
      elif [[ "$OPEN_BACKEND" == yolo_world ]]; then
        DETECTOR_ARGS+=(--model "$YOLO_WEIGHTS")
      else
        die "DETECTOR_BACKEND=$DETECTOR_BACKEND with OPEN_BACKEND=$OPEN_BACKEND requires OPEN_MODEL"
      fi
      if [[ "$OPEN_BACKEND" == yolo_world && -f "$CLIP_WEIGHTS" ]]; then DETECTOR_ARGS+=(--clip-model "$CLIP_WEIGHTS"); fi ;;
    grounding_dino|llmdet)
      [[ -n "$DETECTOR_MODEL" ]] || die "DETECTOR_BACKEND=$DETECTOR_BACKEND requires DETECTOR_MODEL"
      DETECTOR_ARGS+=(--model "$DETECTOR_MODEL") ;;
    pigeon)
      PIGEON_DETECTOR_CONFIG="${PIGEON_DETECTOR_CONFIG:-$REPO/sparx_agency/tasks/mapping/scene_graph/serve/configs/pigeon_mp3d.json}"
      [[ -f "$PIGEON_DETECTOR_CONFIG" ]] || die "DETECTOR_BACKEND=pigeon: no detector preset at $PIGEON_DETECTOR_CONFIG (set PIGEON_DETECTOR_CONFIG)"
      DETECTOR_ARGS=(--config "$PIGEON_DETECTOR_CONFIG" --device "$DETECTOR_DEVICE" --host "$DETECTOR_HOST"
                     --port "$DETECTOR_PORT" --torch-threads "$DETECTOR_THREADS" --classes "$VOCAB")
      if [[ "$DETECTOR_DEVICE" == cpu ]]; then DETECTOR_ARGS+=(--dtype float32); fi ;;
    *) die "unsupported DETECTOR_BACKEND=$DETECTOR_BACKEND (expected yolo_world, closed_open, ascent, grounding_dino, llmdet, or pigeon)" ;;
  esac
  if [[ "$DETECTOR_DEVICE" == cuda* && "$ALLOW_SHARED_GPU" == 1 ]]; then
    DETECTOR_ARGS+=(--allow-shared-gpu)
  fi
}
