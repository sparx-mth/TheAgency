#!/usr/bin/env bash
# One cooperative-FALCON run on SJTU drones in Gazebo: world + fleet + radio + one
# explorer node per drone, for a fixed duration, then a summary.
#
#   run_fleet_sjtu.sh [--config FILE] [--sharing on|off] [--duration S] [--gui] [--skip-build] [--record]
#
# --record adds a side camera to each drone and writes fleet.mp4 (map) and views.mp4 (cameras) into the run
# directory. The extra camera costs render time, so recorded runs are not comparable.
#
# Needs: SJTU_PROJECT_DIR (see robots/SJTU/setup/env.sh), an X display, and the
# fleet venv ($FLEET_PYTHON, default ~/venvs/falcon_fleet/bin/python; see README). $HOST_PYTHON (default
# $FLEET_PYTHON) runs the config query and metrics; set it on a host without the venv's Python 3.10.
# Without ROS 2 Humble on the host, the ROS nodes run in a container of $SJTU_IMAGE.
# Runs land in $FLEET_RUN_ROOT (default ~/falcon_fleet_runs), outside the repo.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
SJTU_SETUP="${REPO_ROOT}/sparx_agency/robots/SJTU/setup"

CONFIG="${SCRIPT_DIR}/config/fleet_sjtu_hospital.yaml"
SHARING="on"
DURATION_S=600
BRINGUP_FLAGS=(--headless)
RECORD=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="${2:?--config needs a file}"; shift 2 ;;
    --sharing) SHARING="${2:?--sharing needs on|off}"; shift 2 ;;
    --duration) DURATION_S="${2:?--duration needs seconds}"; shift 2 ;;
    --gui) BRINGUP_FLAGS=(--gui); shift ;;
    --skip-build) BRINGUP_FLAGS+=(--skip-build); shift ;;
    --record) RECORD=1; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "[fleet] unknown option $1" >&2; exit 2 ;;
  esac
done
case "${SHARING}" in on) SHARING_PARAM=true ;; off) SHARING_PARAM=false ;;
  *) echo "[fleet] --sharing must be on or off" >&2; exit 2 ;; esac

FLEET_PYTHON="${FLEET_PYTHON:-${HOME}/venvs/falcon_fleet/bin/python}"
HOST_PYTHON="${HOST_PYTHON:-${FLEET_PYTHON}}"
[[ -x "${HOST_PYTHON}" ]] || { echo "[fleet] no python at ${HOST_PYTHON}; see README (venv)" >&2; exit 1; }
# This machine has only the base SJTU image; bringup then runs Fast DDS, so the host does too.
: "${SJTU_IMAGE:=sjtu_drone_clean:humble_ros2}"
export SJTU_IMAGE
# shellcheck source=../../../robots/SJTU/setup/env.sh
source "${SJTU_SETUP}/env.sh" || exit 1
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
# Shared memory between the root container and this user sees topics but no data; UDP carries both.
export FASTRTPS_DEFAULT_PROFILES_FILE="${SJTU_SETUP}/fastdds_udp_only.xml"
export FASTDDS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

config_query() { "${HOST_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.config "${CONFIG}" "$1"; }
WORLD="$(config_query --world)"
DRONES=($(config_query --ids))
export SJTU_DRONES="$(config_query --sjtu-drones)"
if [[ "${RECORD}" -eq 1 ]]; then export SJTU_SIDE_CAM=1; else export SJTU_SIDE_CAM=; fi

RUN_DIR="${FLEET_RUN_ROOT:-${HOME}/falcon_fleet_runs}/$(date +%Y%m%d_%H%M%S)_sharing-${SHARING}"
mkdir -p "${RUN_DIR}"
cp "${CONFIG}" "${RUN_DIR}/config.yaml"
CONTAINER="fleet_sjtu_${WORLD}"
NODES_CONTAINER="fleet_nodes_${WORLD}"
echo "[fleet] world ${WORLD}  drones ${DRONES[*]}  sharing ${SHARING}  ${DURATION_S}s  -> ${RUN_DIR}"

# A host without ROS 2 Humble runs the ROS side in the sim's own image, so both ends share one distro.
if [[ -f /opt/ros/humble/setup.bash ]]; then
  NODES_IN_CONTAINER=0
  set +u; source /opt/ros/humble/setup.bash; set -u
  ros_run() { "$@"; }
  # Not `ros_run ... &`: that backgrounds a subshell, $! is the subshell, and a background
  # subshell ignores SIGINT, so every node outlived its run (campaign 3: load 398, sim time halving).
  ros_start() { "$@" & }
else
  NODES_IN_CONTAINER=1
  echo "[fleet] no ROS 2 Humble on this host; ROS nodes run in ${NODES_CONTAINER} (${SJTU_IMAGE})"
  fleet_venv="$(cd "$(dirname "${FLEET_PYTHON}")/.." && pwd)"
  config_dir="$(cd "$(dirname "${CONFIG}")" && pwd)"
  docker rm -f "${NODES_CONTAINER}" >/dev/null 2>&1 || true
  docker run -d --rm --name "${NODES_CONTAINER}" --net=host --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e ROS_LOG_DIR="${RUN_DIR}/ros_log" -e ROS_DOMAIN_ID -e RMW_IMPLEMENTATION \
    -e FASTRTPS_DEFAULT_PROFILES_FILE -e FASTDDS_DEFAULT_PROFILES_FILE -e PYTHONPATH \
    -v "${REPO_ROOT}:${REPO_ROOT}:ro" -v "${fleet_venv}:${fleet_venv}:ro" -v "${config_dir}:${config_dir}:ro" \
    -v "${RUN_DIR}:${RUN_DIR}" --entrypoint sleep "${SJTU_IMAGE}" infinity >/dev/null
  ros_run() {
    docker exec -w "${REPO_ROOT}" "${NODES_CONTAINER}" bash -c \
      'source /opt/ros/humble/setup.bash && exec "$@"' ros_run "$@"
  }
  ros_start() { ros_run "$@" & }   # signals do not cross docker exec; cleanup pkills inside instead
fi

PIDS=()
cleanup() {
  echo "[fleet] stopping"
  if [[ "${NODES_IN_CONTAINER}" -eq 1 ]]; then
    # docker exec does not forward signals, and the nodes save their maps on SIGINT.
    docker exec "${NODES_CONTAINER}" pkill -INT -f sparx_agency.tasks.planning.falcon_fleet 2>/dev/null || true
  fi
  for pid in "${PIDS[@]}"; do kill -INT "${pid}" 2>/dev/null || true; done
  sleep 5
  # Nodes get SIGINT first so they save their maps; anything still alive would haunt the next run.
  for pid in "${PIDS[@]}"; do kill -TERM "${pid}" 2>/dev/null || true; done
  docker stop "${CONTAINER}" >/dev/null 2>&1 || true
  [[ "${NODES_IN_CONTAINER}" -eq 1 ]] && docker stop "${NODES_CONTAINER}" >/dev/null 2>&1 || true
  "${HOST_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.metrics "${RUN_DIR}" | tee "${RUN_DIR}/summary.json"
}
trap cleanup EXIT

"${SJTU_SETUP}/bringup_world.sh" "${BRINGUP_FLAGS[@]}" --rmw fastrtps --name "${CONTAINER}" "${WORLD}" \
  > "${RUN_DIR}/sim.log" 2>&1 &
PIDS+=($!)

echo "[fleet] waiting for every drone's odometry (a first build can take minutes; see sim.log)"
for _ in $(seq 1 600); do
  topics="$(ros_run ros2 topic list 2>/dev/null || true)"
  missing=0
  for d in "${DRONES[@]}"; do grep -qx "/${d}/odom" <<< "${topics}" || missing=1; done
  [[ "${missing}" -eq 0 ]] && break
  kill -0 "${PIDS[0]}" 2>/dev/null || { echo "[fleet] the world died; see ${RUN_DIR}/sim.log" >&2; exit 1; }
  sleep 1
done
[[ "${missing}" -eq 0 ]] || { echo "[fleet] drones never appeared; see ${RUN_DIR}/sim.log" >&2; exit 1; }

NODE_ARGS=(-p "config:=${CONFIG}" -p "run_dir:=${RUN_DIR}" -p use_sim_time:=true)
ros_start "${FLEET_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.fleet_radio_node --ros-args \
  -r __node:=fleet_radio "${NODE_ARGS[@]}" > "${RUN_DIR}/radio.log" 2>&1
PIDS+=($!)
for d in "${DRONES[@]}"; do
  ros_start "${FLEET_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.falcon_fleet_node --ros-args \
    -r "__node:=falcon_fleet_${d}" -p "drone_id:=${d}" -p "sharing:=${SHARING_PARAM}" "${NODE_ARGS[@]}" \
    > "${RUN_DIR}/${d}.log" 2>&1
  PIDS+=($!)
done

if [[ "${RECORD}" -eq 1 ]]; then
  ros_start "${FLEET_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.fleet_recorder_node --ros-args \
    -r __node:=fleet_recorder -p "title:=sharing ${SHARING}" "${NODE_ARGS[@]}" > "${RUN_DIR}/recorder.log" 2>&1
  PIDS+=($!)
  echo "[fleet] recording ${RUN_DIR}/fleet.mp4 and views.mp4"
fi

echo "[fleet] flying for ${DURATION_S}s (Ctrl-C ends early and still summarizes)"
sleep "${DURATION_S}"
