#!/usr/bin/env bash
# Repeated sharing-on vs sharing-off trials over several spawn pairs, then a campaign summary.
#
#   campaign_sjtu.sh [--repeats N] [--duration S] [--pairs "d1:..;d2:..|d1:..;d2:.."]
#
# Arm order alternates trial by trial so slow drift (warm caches, a busy CPU) does
# not favour one arm. Results: $FLEET_RUN_ROOT/campaign_<stamp>/ (default ~/falcon_fleet_runs).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
BASE_CONFIG="${SCRIPT_DIR}/config/fleet_sjtu_hospital.yaml"
REPEATS=2
DURATION_S=300
# Starts the scene-graph search campaign already flies from in the hospital, paired up.
PAIRS="d1:1,1,2,0;d2:5,10,2,3.14|d1:-6,-12,2,1.57;d2:-8,8,2,-1.57|d1:1,1,2,0;d2:-6,-12,2,1.57|d1:5,10,2,3.14;d2:-8,8,2,-1.57"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --repeats) REPEATS="${2:?}"; shift 2 ;;
    --duration) DURATION_S="${2:?}"; shift 2 ;;
    --pairs) PAIRS="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "[campaign] unknown option $1" >&2; exit 2 ;;
  esac
done

FLEET_PYTHON="${FLEET_PYTHON:-${HOME}/venvs/falcon_fleet/bin/python}"
CAMPAIGN_DIR="${FLEET_RUN_ROOT:-${HOME}/falcon_fleet_runs}/campaign_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${CAMPAIGN_DIR}/configs"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
IFS='|' read -r -a PAIR_LIST <<< "${PAIRS}"
echo "[campaign] ${#PAIR_LIST[@]} pairs x ${REPEATS} repeats x 2 arms, ${DURATION_S}s each -> ${CAMPAIGN_DIR}"

trial=0
for repeat in $(seq 1 "${REPEATS}"); do
  for index in "${!PAIR_LIST[@]}"; do
    pair="P$((index + 1))"
    config="${CAMPAIGN_DIR}/configs/${pair}.yaml"
    "${FLEET_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.config "${BASE_CONFIG}" \
      --write-with-spawns "${PAIR_LIST[${index}]}" "${config}"
    if (( trial % 2 == 0 )); then arms=(on off); else arms=(off on); fi
    for arm in "${arms[@]}"; do
      echo "[campaign] ${pair} repeat ${repeat} sharing ${arm}"
      before="$(ls -d "${CAMPAIGN_DIR}"/*_sharing-* 2>/dev/null | wc -l)"
      FLEET_RUN_ROOT="${CAMPAIGN_DIR}" "${SCRIPT_DIR}/run_fleet_sjtu.sh" --config "${config}" \
        --sharing "${arm}" --duration "${DURATION_S}" --skip-build > /dev/null 2>&1 || true
      run_dir="$(ls -d "${CAMPAIGN_DIR}"/*_sharing-* 2>/dev/null | tail -1)"
      if [[ "$(ls -d "${CAMPAIGN_DIR}"/*_sharing-* 2>/dev/null | wc -l)" -gt "${before}" ]]; then
        echo "${pair} ${repeat}" > "${run_dir}/trial.txt"
      else
        echo "[campaign] ${pair} repeat ${repeat} sharing ${arm}: no run directory created" >&2
      fi
      sleep 5   # let the previous container release its name
    done
    trial=$((trial + 1))
  done
done

"${FLEET_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.campaign "${CAMPAIGN_DIR}"
