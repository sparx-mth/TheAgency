# Sourced by run_benchmark.sh after services are ready. Keep the same arrays for preflight and evaluation.
DATA_ARGS=(--version "$VERSION" --split "$SPLIT" --episodes-dir "$MP3D_EPISODES_DIR" --scenes-dir "$MP3D_SCENES_DIR")
CHILD_ARGS=(--seed "$SEED" --gpu-device "$GPU_DEVICE")
if [[ "$PERCEPTION" == ground-truth ]]; then CHILD_ARGS+=("${PERCEPTION_FLAGS[@]}")
else CHILD_ARGS+=(--detector-url "$DETECTOR_URL" --detector-backend "$DETECTOR_BACKEND"); fi
[[ "$AGENT" == rpt ]] && CHILD_ARGS+=(--explorer frontier)
[[ "$RECORD" == 1 ]] && CHILD_ARGS+=(--record)
[[ "$RECORD_LOG" == 1 ]] && CHILD_ARGS+=(--record-log-only)
[[ "$LEAN" == 1 ]] && CHILD_ARGS+=(--lean)
[[ "$ALLOW_SHARED_GPU" == 1 ]] && CHILD_ARGS+=(--allow-shared-gpu)
[[ ${#SEGMENTER_FLAGS[@]} -gt 0 ]] && CHILD_ARGS+=("${SEGMENTER_FLAGS[@]}")
[[ ${#RENDER_FLAGS[@]} -gt 0 ]] && CHILD_ARGS+=("${RENDER_FLAGS[@]}")
CHILD_ARGS+=("${EXTRA[@]}")
VALIDATE_ARGS=()
[[ "$VALIDATE_STARTS" == 1 ]] && VALIDATE_ARGS+=(--validate-starts)
[[ "$EXCLUDE_UNREACHABLE" == 1 ]] && VALIDATE_ARGS+=(--exclude-unreachable)

PREFLIGHT_ARGS=("${DATA_ARGS[@]}" "${CHILD_ARGS[@]}" --preflight --skip-scene-hashes)
if [[ -n "$SCENE" ]]; then
  PREFLIGHT_ARGS+=(--scenes "$SCENE")
  [[ -n "$LIMIT" ]] && PREFLIGHT_ARGS+=(--limit "$LIMIT")
elif [[ ${#SCENES[@]} -gt 0 ]]; then PREFLIGHT_ARGS+=(--scenes "${SCENES[@]}" --limit 1)
else PREFLIGHT_ARGS+=(--limit 1); fi
say "preflight" | tee -a "$LOG"
"${RENDER_WRAP[@]}" "$HAB_PY" -m "$RUN_MODULE" "${PREFLIGHT_ARGS[@]}" > "$SERVICE_DIR/preflight.json" \
  || { cat "$SERVICE_DIR/preflight.json"; die "preflight refused the run (see $SERVICE_DIR/preflight.json)"; }
"$HAB_PY" - "$SERVICE_DIR/preflight.json" "$SMOKE" "$SCENE" <<'PY'
import json, sys
config = json.load(open(sys.argv[1]))["configuration"]
print("  protocol: %s | habitat-sim %s (reference match: %s) | navmesh: %s" % (
    config["protocol_id"], config["runtime"].get("habitat-sim"), config["reference_habitat_sim_version_match"], config["protocol"]["navmesh"]))
if sys.argv[3]:
    print("  episodes selected in %s: %d" % (sys.argv[3], len(config["selected_episode_ids"])))
else:
    print("  the preflight selected %d episode(s) to check the configuration; the campaign runs %s" % (
        len(config["selected_episode_ids"]), "the smoke cover" if sys.argv[2] == "1" else "every scene of the split"))
print("  method: %s | lean records: %s | publishable: %s" % (config["method"]["method"], config["lean_records"], config["publishable"]))
rec = config.get("recording") or {}
print("  recording: %s" % ("off" if not rec.get("enabled") else
                           "log only (steps.jsonl, trajectory.csv, map journal; no video)" if not rec.get("video", True) else
                           "video at %s fps%s" % (rec.get("fps"), " + stills" if rec.get("frames") else "")))
llm = config["method"].get("llm")
if llm and config["method"].get("pipeline_variant") == "rpt":
    print("  frontier VLM: %s at %s" % (llm["model"], llm["base_url"]))
    if "ascent_runtime" in config["method"]:
        native = config["method"]["ascent_runtime"]
        print("  ASCENT: %s (%s); target closing: %s" % (native["source"]["ascent"][:8], native["packages"]["profile"],
              "BLIP-2 pretrain ITC + PointNav" if "ascent_closing" in config["method"] else "legacy ablation"))
else:
    print("  llm: %s" % ("none" if not llm else "%s (labels) + %s (node oracle) at %s" %
                          (llm["model"], llm["reasoning_model"], llm["base_url"])))
if config.get("perception") == "ground-truth":
    oracle = config["method"]["ground_truth"]
    print("  perception: GROUND TRUTH -- habitat-sim semantic sensor in place of %s (confidence %.1f, min %d px per instance); "
          "the run is NOT a benchmark result" % (" and ".join(oracle["bypassed"]), oracle["confidence"], oracle["min_pixels"]))
else:
    print("  detector: %s" % config["method"]["detector"]["metadata"].get("backend"))
print("  renderer: %s" % config.get("renderer", "cuda gpu"))
segmenter = config["method"].get("segmenter")
if config.get("perception") == "ground-truth":
    print("  segmentation: %s" % ("ON -- exact instance masks from the semantic sensor" if segmenter else "off (ground-truth boxes read the box way; policy config)"))
else:
    print("  segmentation: %s" % ("ON -- %s on %s at %s" % (segmenter["model"], segmenter["device"], config["method"].get("segmenter_url"))
                                  if segmenter else "off (box depth)"))
PY
if [[ "$PREFLIGHT" == 1 ]]; then say "preflight only: done"; exit 0; fi
date -u +%FT%TZ > "$SERVICE_DIR/started_utc.txt"

if [[ -n "$SCENE" ]]; then
  RUN_ARGS=("${DATA_ARGS[@]}" "${CHILD_ARGS[@]}" "${VALIDATE_ARGS[@]}" --scenes "$SCENE" --output "$OUTPUT")
  [[ -n "$LIMIT" ]] && RUN_ARGS+=(--limit "$LIMIT")
  [[ -f "$OUTPUT/run.json" && -f "$OUTPUT/episodes.jsonl" ]] && { say "resuming the frozen run in $OUTPUT" | tee -a "$LOG"; RUN_ARGS+=(--resume "${ACCEPT[@]}"); }
  say "running $SCENE; progress: $OUTPUT/progress.json  (watch: $0 --status $OUTPUT)" | tee -a "$LOG"
  set +e
  "${RENDER_WRAP[@]}" "$HAB_PY" -u -m "$RUN_MODULE" "${RUN_ARGS[@]}" 2>&1 | tee -a "$LOG"
  RUN_CODE=${PIPESTATUS[0]}
  set -e
  [[ "$RUN_CODE" == 0 ]] || die "mp3d.run exited with $RUN_CODE (see $LOG); rerun the same command with --output $OUTPUT to resume"
  "$HAB_PY" -m "$PROGRESS_MODULE" "$OUTPUT" --summary | tee -a "$LOG"
  say "results: $OUTPUT/summary.json (metrics), comparison.md + audit.json (vs published, both success radii), episodes.jsonl${RECORD:+, recordings/}"
  exit 0
fi

CAMPAIGN_ARGS=("$OUTPUT" --version "$VERSION" --split "$SPLIT" --episodes-dir "$MP3D_EPISODES_DIR" --scenes-dir "$MP3D_SCENES_DIR")
[[ -n "$LIMIT" ]] && CAMPAIGN_ARGS+=(--limit "$LIMIT")
CAMPAIGN_ARGS+=(--jobs "$JOBS")
[[ "$SMOKE" == 1 ]] && CAMPAIGN_ARGS+=(--smoke)
[[ -n "$EPISODE_FILE" ]] && CAMPAIGN_ARGS+=(--episode-ids-file "$EPISODE_FILE")
[[ -n "$STALL_MINUTES" ]] && CAMPAIGN_ARGS+=(--stall-minutes "$STALL_MINUTES")
[[ ${#SCENES[@]} -gt 0 ]] && CAMPAIGN_ARGS+=(--scenes "${SCENES[@]}")
if [[ -f "$OUTPUT/campaign.json" ]] || ls -d "$OUTPUT"/*/ > /dev/null 2>&1; then
  say "resuming: $OUTPUT already holds scenes (finished ones are kept, started ones continue)" | tee -a "$LOG"
  CAMPAIGN_ARGS+=(--resume)
fi
EXTRA_OLLAMA_PIDS=() CAMPAIGN_PID=""
if [[ -n "$SHARD_EPISODES" ]]; then
  CAMPAIGN_ARGS+=(--shard-episodes "$SHARD_EPISODES" --vram-cap "${VRAM_CAP:-0.88}" --renderer-mib "${HABITAT_VRAM_MIB:-1400}")
  [[ -n "$JOBS_FILE" ]] && CAMPAIGN_ARGS+=(--jobs-file "$JOBS_FILE")
fi
if [[ -n "$SHARD_EPISODES" && "$DETECTOR_BACKEND" != ascent ]]; then
  LLM_URLS=("$LLM_BASE_URL")
  LLM_HOST_PORT="${LLM_BASE_URL#http://}"
  for (( k = 1; k < LLM_SERVERS; k++ )); do
    PORT=$(( ${LLM_HOST_PORT##*:} + k )) URL="http://${LLM_HOST_PORT%:*}:$(( ${LLM_HOST_PORT##*:} + k ))"
    if curl -fsS --max-time 5 "$URL/api/tags" > /dev/null 2>&1; then
      say "LLM server $URL already answers (left running)" | tee -a "$LOG"
    else
      say "starting ollama $((k + 1)) of $LLM_SERVERS at $URL ($OLLAMA_NUM_PARALLEL request slot(s), default context $OLLAMA_CONTEXT_LENGTH)" | tee -a "$LOG"
      CUDA_VISIBLE_DEVICES="$OLLAMA_CUDA_VISIBLE_DEVICES" OLLAMA_HOST="${URL#http://}" OLLAMA_MODELS="$OLLAMA_MODELS_DIR" \
        OLLAMA_NUM_PARALLEL="$OLLAMA_NUM_PARALLEL" OLLAMA_CONTEXT_LENGTH="$OLLAMA_CONTEXT_LENGTH" \
        OLLAMA_KEEP_ALIVE="$LLM_KEEP_ALIVE" ollama serve > "$SERVICE_DIR/ollama_$PORT.log" 2>&1 &
      EXTRA_OLLAMA_PIDS+=($!)
      objnav_wait_for_url "$URL/api/tags" 120 "Ollama at $URL"
    fi
    LLM_URLS+=("$URL")
  done
  CAMPAIGN_ARGS+=(--llm-urls "${LLM_URLS[@]}")
  if [[ "$AGENT" == rpt && "$LLM_BACKEND" == ollama ]]; then
    for URL in "${LLM_URLS[@]}"; do
      curl -fsS --max-time 300 "$URL/api/chat" -d "{\"model\": \"$LLM_MODEL\", \"stream\": false, \"keep_alive\": \"$LLM_KEEP_ALIVE\", \"messages\": [], \"options\": {\"num_ctx\": $LLM_NUM_CTX, \"num_batch\": $LLM_NUM_BATCH}}" > /dev/null \
        || die "the LLM server at $URL did not answer a warm-up request"
    done
    say "VLM servers warm: ${LLM_URLS[*]} ($LLM_MODEL at a $LLM_NUM_CTX-token window)" | tee -a "$LOG"
  fi
fi
objnav_launcher_cleanup() {
  if [[ -n "$CAMPAIGN_PID" ]] && kill -0 "$CAMPAIGN_PID" 2> /dev/null; then
    kill -TERM "$CAMPAIGN_PID" 2> /dev/null || true; wait "$CAMPAIGN_PID" 2> /dev/null || true
  fi
  for pid in "${EXTRA_OLLAMA_PIDS[@]}"; do kill -TERM "$pid" 2> /dev/null || true; wait "$pid" 2> /dev/null || true; done
}
say "campaign ($AGENT): $(if [[ "$SMOKE" == 1 ]]; then echo "the smoke cover, one episode per scene"; elif [[ -n "$EPISODE_FILE" ]]; then echo "the $("$HAB_PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$EPISODE_FILE") episodes listed in $EPISODE_FILE"; elif [[ -n "$LIMIT" ]]; then echo "$LIMIT ${CATEGORY:+$CATEGORY }episode(s) per scene"; elif [[ "$SPLIT" == val ]]; then echo "every ${CATEGORY:+$CATEGORY }episode of the split ($PUBLISHED_EPISODES over $PUBLISHED_SCENES scenes)"; else echo "every ${CATEGORY:+$CATEGORY }episode of the $SPLIT split"; fi), $(if [[ -n "$SHARD_EPISODES" ]]; then echo "in shards of at most $SHARD_EPISODES episodes"; else echo "one process per scene"; fi), $JOBS at once; progress under $OUTPUT/<scene>/  (watch: $0 --status $OUTPUT)" | tee -a "$LOG"
set +e
"${RENDER_WRAP[@]}" "$HAB_PY" -u -m "$CAMPAIGN_MODULE" "${CAMPAIGN_ARGS[@]}" -- "${CHILD_ARGS[@]}" "${VALIDATE_ARGS[@]}" "${ACCEPT[@]}" > >(tee -a "$LOG") 2>&1 &
CAMPAIGN_PID=$!
wait "$CAMPAIGN_PID"
RUN_CODE=$?
CAMPAIGN_PID=""
set -e
[[ "$RUN_CODE" == 0 ]] || die "the campaign exited with $RUN_CODE (see $LOG and $OUTPUT/<scene>/run.json); rerun the same command with --output $OUTPUT to resume the unfinished scenes"
say "results: $OUTPUT/campaign_summary.json (the split's SR/SPL/SoftSPL and whether it is complete), campaign_metrics.csv (per scene), <scene>/comparison.md (vs published)${RECORD:+, recordings/}"
