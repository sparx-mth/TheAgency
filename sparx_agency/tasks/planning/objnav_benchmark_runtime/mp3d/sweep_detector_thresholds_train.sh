#!/usr/bin/env bash
# Sweep global per-detector confidence thresholds (closed-set DFINE_CONF and open-vocab DETECTOR_CONF)
# strictly on MP3D train scenes. Never tunes on val, and never uses per-class thresholds.
#
# Usage (office GPU workstation):
#   DFINE_MODEL=/path/to/dfine_x_obj2coco \
#   OPEN_MODEL=/path/to/grounding_dino \
#   mp3d/sweep_detector_thresholds_train.sh \
#     --dfine-confs "0.35 0.45 0.55" \
#     --open-confs "0.05 0.15" \
#     --episodes-per-scene 10 \
#     --scenes 17DRP5sb8fy 1LXtFkjw3qL \
#     [--agent rpt|falcon-yolo] [--policy-config path.json] [--jobs 2] [--dry-run]
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${OBJNAV_REPO:-$(cd -- "$HERE/../../../../.." && pwd)}"

if [[ "${SPLIT:-train}" != "train" ]]; then
  echo "ERROR: threshold calibration must run on SPLIT=train, never SPLIT=${SPLIT}" >&2
  exit 2
fi

DFINE_CONFS="${DFINE_CONFS:-0.35 0.45 0.55}"
OPEN_CONFS="${OPEN_CONFS:-0.05}"
EPISODES_PER_SCENE="${EPISODES_PER_SCENE:-10}"
AGENT="${AGENT:-rpt}"
JOBS="${JOBS:-1}"
POLICY_CONFIG="${POLICY_CONFIG:-$HERE/sets/policy_frontier_v3.json}"
OUT_ROOT="${OUT_ROOT:-$REPO/runs/mp3d_train_threshold_sweep}"
SCENES=()
EXTRA=()
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dfine-confs) DFINE_CONFS="$2"; shift 2 ;;
    --open-confs) OPEN_CONFS="$2"; shift 2 ;;
    --episodes-per-scene) EPISODES_PER_SCENE="$2"; shift 2 ;;
    --agent) AGENT="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --policy-config) POLICY_CONFIG="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --scenes) shift; while [[ $# -gt 0 && "$1" != --* ]]; do SCENES+=("$1"); shift; done ;;
    --dry-run) DRY_RUN=1; shift ;;
    --) shift; EXTRA+=("$@"); break ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

[[ -n "${DFINE_MODEL:-}" ]] || { echo "ERROR: set DFINE_MODEL to the local D-FINE checkpoint directory" >&2; exit 2; }
OPEN_BACKEND="${OPEN_BACKEND:-grounding_dino}"
if [[ "$OPEN_BACKEND" != "yolo_world" && -z "${OPEN_MODEL:-}" ]]; then
  echo "ERROR: set OPEN_MODEL for OPEN_BACKEND=$OPEN_BACKEND" >&2
  exit 2
fi

export SPLIT=train
export DETECTOR_BACKEND=closed_open
export OPEN_BACKEND
export LLM_MAX_TOKENS="${LLM_MAX_TOKENS:-96}"

for dconf in $DFINE_CONFS; do
  for oconf in $OPEN_CONFS; do
    tag="dfine_${dconf//./p}_open_${oconf//./p}"
    out_dir="$OUT_ROOT/$tag"
    cmd=("$HERE/run_benchmark.sh"
      --agent "$AGENT"
      --detector-backend closed_open
      --output "$out_dir"
      --jobs "$JOBS"
      --episodes-per-scene "$EPISODES_PER_SCENE")
    [[ -n "$POLICY_CONFIG" && "$AGENT" != "falcon-yolo" ]] && cmd+=(--policy-config "$POLICY_CONFIG")
    [[ ${#SCENES[@]} -gt 0 ]] && cmd+=(--scenes "${SCENES[@]}")
    cmd+=("${EXTRA[@]}")
    echo "[train-sweep] DFINE_CONF=$dconf DETECTOR_CONF=$oconf LLM_MAX_TOKENS=$LLM_MAX_TOKENS -> $out_dir"
    if [[ "$DRY_RUN" == 1 ]]; then
      printf '  %q' "${cmd[@]}"; printf '\n'
    else
      DFINE_CONF="$dconf" DETECTOR_CONF="$oconf" "${cmd[@]}"
    fi
  done
done
