#!/usr/bin/env bash
# Single-command launcher for the 7-block MP3D frontier clustering ablation (500 locked episodes x 8 variants).
#
# Target compute profile: NVIDIA RTX 4090 (24 GiB VRAM) / Intel Core i9 / 64 GiB RAM.
# - Skips ROS completely (never sources ROS1/ROS2; strips ROS env vars).
# - Detects or provisions an isolated Python virtual environment (.venv_ablation) for the
#   orchestrator and statistical analysis suite.
# - Dynamically calibrates parallel worker count at runtime on the execution machine.
# - Crash-resumable by default (--resume); automatically builds FINAL_COMPARISON_REPORT.md on completion.
#
# Usage (from repository root on the RTX 4090 machine):
#   ./scripts/run_clustering_ablation.sh
#
# Common overrides:
#   ./scripts/run_clustering_ablation.sh --perception ground-truth
#   ./scripts/run_clustering_ablation.sh --workers 6
#   ./scripts/run_clustering_ablation.sh --dry-run
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Explicitly isolate from ROS1/ROS2 environments.
for var in $(env | awk -F= '/^(ROS_|AMENT_|COLCON_|RMW_)/ {print $1}'); do
  unset "$var"
done
# Sourced ROS setups also inject Python packages and pytest plugins through PYTHONPATH.
export PYTHONPATH="$REPO_ROOT"

say() { printf '[ablation %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

# 1. Detect or create isolated Python virtual environment (.venv_ablation) for orchestration & analysis.
VENV_DIR="${ABLATION_VENV:-$REPO_ROOT/.venv_ablation}"
ORCH_PY="${ABLATION_PYTHON:-}"
# Include eager exploration/topology imports used by isolation checks and dry runs.
ORCH_DEPS=(numpy scipy opencv-python-headless PyYAML networkx scikit-image requests pytest)
ORCH_IMPORTS='import numpy, scipy, cv2, yaml, networkx, skimage, requests'

if [[ -z "$ORCH_PY" ]]; then
  if [[ -x "$VENV_DIR/bin/python" ]]; then
    ORCH_PY="$VENV_DIR/bin/python"
  elif [[ -x "$REPO_ROOT/.venv/bin/python" ]] && "$REPO_ROOT/.venv/bin/python" -c "$ORCH_IMPORTS" >/dev/null 2>&1; then
    ORCH_PY="$REPO_ROOT/.venv/bin/python"
  else
    BASE_PY="$(command -v python3 || command -v python)"
    [[ -n "$BASE_PY" ]] || { echo "ERROR: python3 not found on PATH" >&2; exit 1; }
    say "Creating isolated virtual environment at $VENV_DIR"
    "$BASE_PY" -m venv "$VENV_DIR"
    ORCH_PY="$VENV_DIR/bin/python"
    "$ORCH_PY" -m pip install --upgrade pip >/dev/null
    "$ORCH_PY" -m pip install "${ORCH_DEPS[@]}"
  fi
fi

# Verify required lightweight orchestration/analysis packages are importable.
if ! "$ORCH_PY" -c "$ORCH_IMPORTS" >/dev/null 2>&1; then
  if [[ "$ORCH_PY" == "$VENV_DIR/bin/python" ]]; then
    say "Installing missing dependencies into $VENV_DIR"
    "$ORCH_PY" -m pip install "${ORCH_DEPS[@]}"
  else
    echo "ERROR: $ORCH_PY is missing an orchestration dependency (${ORCH_DEPS[*]}); unset ABLATION_PYTHON to auto-create $VENV_DIR" >&2
    exit 1
  fi
fi

# 2. Discover Habitat-Sim & detector interpreters automatically if not explicitly exported (real runs only).
IS_DRY_RUN=0
RUN_DIR="$REPO_ROOT/runs/clustering_ablation_7blocks"
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [[ "${ARGS[$i]}" == "--dry-run" ]]; then
    IS_DRY_RUN=1
  elif [[ "${ARGS[$i]}" == "--output" && $((i + 1)) -lt ${#ARGS[@]} ]]; then
    RUN_DIR="${ARGS[$((i + 1))]}"
  fi
done

if [[ "$IS_DRY_RUN" == 0 ]]; then
  if [[ -z "${HAB_PY:-}" ]]; then
    for cand in \
      "$HOME/miniconda3/envs/objnav-habitat/bin/python" \
      "$HOME/miniconda3/envs/habitat/bin/python" \
      "$HOME/mambaforge/envs/objnav-habitat/bin/python" \
      "$HOME/mambaforge/envs/habitat/bin/python"; do
      if [[ -x "$cand" ]]; then
        export HAB_PY="$cand"
        break
      fi
    done
  fi
  if [[ -z "${DETECT_PY:-}" ]]; then
    for cand in \
      "$HOME/.venvs/objnav-detector/bin/python" \
      "$HOME/miniconda3/envs/detector_bench/bin/python" \
      "${HAB_PY:-}"; do
      if [[ -n "$cand" && -x "$cand" ]]; then
        export DETECT_PY="$cand"
        break
      fi
    done
  fi
  say "Orchestrator Python : $ORCH_PY"
  say "Habitat Python      : ${HAB_PY:-<auto-detect in runner>}"
  say "Detector Python     : ${DETECT_PY:-<auto-detect in runner>}"
else
  say "Dry-run mode enabled (orchestrator: $ORCH_PY; GPU/Habitat bypassed)"
fi

# 3. Execute the 8-variant (baseline + 7 blocks) locked 500-episode ablation runner.
"$ORCH_PY" -u "$REPO_ROOT/scripts/run_clustering_ablation.py" "$@"

# 4. Run standalone comparative analysis script to guarantee FINAL_COMPARISON_REPORT.md is fresh.
if [[ "$IS_DRY_RUN" == 1 && "$RUN_DIR" == "$REPO_ROOT/runs/clustering_ablation_7blocks" ]]; then
  REPORT_DIR="$REPO_ROOT/runs/clustering_ablation_7blocks/dry_run"
else
  REPORT_DIR="$RUN_DIR"
fi

say "Refreshing deep comparative analysis report in $REPORT_DIR"
"$ORCH_PY" -u "$REPO_ROOT/scripts/analyze_clustering_ablation.py" --run-dir "$REPORT_DIR"
say "Done. Final report: $REPORT_DIR/FINAL_COMPARISON_REPORT.md"

