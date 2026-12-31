#!/usr/bin/env bash
# One cooperative-FALCON run on Sphera Roosters: per drone the existing ROBOTICAN bridge (GT pose, RTP
# video, DA3 depth, command unit) plus rooster_fleet_shim_node, then the radio and one explorer per drone.
#
#   run_fleet_sphera.sh [--config FILE] [--drones R1,R2] [--sharing on|off] [--duration S] [--record]
#                       [--control stick|velocity] [--depth da3|scan [--scan DIR]] [--zones FILE [--target NAME [--prior]]] [--keep-frames]
#
# --record adds fleet.mp4 + views.mp4 (map and cameras) and logs depth, rendered afterwards as voxels.mp4.
# --control velocity (default) flies on the FCU's body-velocity setpoints in PX4 offboard; stick flies on stick
# deflections through the command unit, ~5x shakier (run 20261221_105931 against 104823).
# --depth scan replaces DA3 with exact depth ray cast through a Sphera Voxel Mapper scan of the scenario (--scan,
# default the 21.12 rooster-town-3 box scan): a run that differs from a DA3 run in its depth errors alone.
# A config with a `search` section checks ground-truth sightings against that same scan, and the run ends once
# every drone has stopped on the find (search_<id>.json), or at --duration.
# --zones spawns that file's objects before takeoff (Sphera never saves spawned actors); --target names the
# zone object the run hunts and writes its `search` section into the run's config. --prior adds the oracle
# prior: a sighted landmark of the target zone's type pulls every drone's relocations toward it.
# --keep-frames saves each camera's full-resolution frame every 2 s as RUN_DIR/frames/<id>_<unix time>.jpg.
#
# Needs a Sphera scenario already playing with those Roosters (skill start-sphera), and the `it` (Foxy,
# RQS interfaces) and `robotican_dev` (Humble, DA3 TensorRT) containers running. Everything is on ROS
# domain 6 over Cyclone pinned to the LAN interface: Foxy fails to create nodes without the pin.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
CONFIG="${REPO_ROOT}/sparx_agency/tasks/planning/falcon_fleet/config/fleet_sphera_rooster_3.yaml"
DRONES_CSV=""
SHARING=on
DURATION_S=600
RECORD=0
CONTROL=velocity
DEPTH=da3
SCAN_DIR="${HOME}/SpheraAssets/mapping/map_2026-12-21_14-50-52"
ZONES=""
TARGET=""
PRIOR=""
KEEP_FRAMES=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="${2:?}"; shift 2 ;;
    --drones) DRONES_CSV="${2:?}"; shift 2 ;;
    --sharing) SHARING="${2:?}"; shift 2 ;;
    --duration) DURATION_S="${2:?}"; shift 2 ;;
    --record) RECORD=1; shift ;;
    --control) CONTROL="${2:?}"; shift 2 ;;
    --depth) DEPTH="${2:?}"; shift 2 ;;
    --scan) SCAN_DIR="$(cd "${2:?}" && pwd)"; shift 2 ;;
    --zones) ZONES="$(realpath "${2:?}")"; shift 2 ;;
    --target) TARGET="${2:?}"; shift 2 ;;
    --prior) PRIOR="--prior"; shift ;;
    --keep-frames) KEEP_FRAMES=1; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[[ "${SHARING}" == on || "${SHARING}" == off ]] || { echo "--sharing on|off" >&2; exit 2; }
[[ "${CONTROL}" == stick || "${CONTROL}" == velocity ]] || { echo "--control stick|velocity" >&2; exit 2; }
[[ "${DEPTH}" == da3 || "${DEPTH}" == scan ]] || { echo "--depth da3|scan" >&2; exit 2; }
[[ "${DEPTH}" == da3 || -f "${SCAN_DIR}/scan.ply" ]] || { echo "no scan.ply in ${SCAN_DIR}" >&2; exit 2; }
[[ -z "${TARGET}" || -n "${ZONES}" ]] || { echo "--target needs --zones" >&2; exit 2; }
[[ -z "${PRIOR}" || -n "${TARGET}" ]] || { echo "--prior needs --target" >&2; exit 2; }
SHARING_PARAM=$([[ "${SHARING}" == on ]] && echo true || echo false)
# Scan depth is exact: snapping its wall bottoms to the floor erased walls (run 20261221_160331).
FLOOR_MARGIN_M=$([[ "${DEPTH}" == scan ]] && echo 0.0 || echo 0.45)

FLEET_PYTHON="${FLEET_PYTHON:-${HOME}/venvs/falcon_fleet/bin/python}"
NODES_IMAGE="${NODES_IMAGE:-theagency:robotican}"
DA3_ENGINE="${DA3_ENGINE:-${HOME}/depth_anything_ws/src/ros2-depth-anything-v3-trt/onnx/DA3METRIC-LARGE/DA3METRIC-LARGE_fp16_546x364_trt10_15.engine}"
CALIB_YAML="${REPO_ROOT}/sparx_agency/robots/ROBOTICAN/config/camera_rooster_calib_540_360.yaml"
FLEET_CALIB_YAML="${REPO_ROOT}/sparx_agency/robots/ROBOTICAN/config/camera_rooster_sphera_fleet_540_360.yaml"
HOLD_RANGER_M=1.3       # the command unit's own open-loop hover wandered 1.3-3.3 m; this holds on the ranger
DA3_SCALE_DIVISOR=273.0   # DA3 reads ~10% short in Sphera; see the fleet calib yaml
VIDEO_WIDTH=320          # the shim's /<id>/front/image_raw for views.mp4, only with --record
RTP_BASE_PORT=5100     # video_trigger -> frame publisher; Sphera's own GDP ports 5001/5003/5005 are another stream
LAN_IP="${LAN_IP:-$(ip route get 1.1.1.1 | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

if [[ -n "${DRONES_CSV}" ]]; then IFS=, read -ra DRONES <<<"${DRONES_CSV}"
else read -ra DRONES <<<"$("${FLEET_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.config "${CONFIG}" --ids)"; fi
for ctr in it robotican_dev; do
  docker ps --format '{{.Names}}' | grep -qx "${ctr}" || { echo "container ${ctr} is not running" >&2; exit 1; }
done

RUN_DIR="${FLEET_RUN_ROOT:-${HOME}/falcon_fleet_runs/sphera}/$(date +%Y%m%d_%H%M%S)_sharing-${SHARING}"
RUN_DIR="$(realpath -m "${RUN_DIR}")"
mkdir -p "${RUN_DIR}"
if [[ -n "${TARGET}" ]]; then
  "${FLEET_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.sphera_zones "${ZONES}" \
    --with-target "${CONFIG}" "${TARGET}" "${RUN_DIR}/config.yaml" ${PRIOR}
  CONFIG="${RUN_DIR}/config.yaml"
else
  cp "${CONFIG}" "${RUN_DIR}/config.yaml"
fi
NODES_CONTAINER=fleet_nodes_sphera
echo "[sphera] drones ${DRONES[*]}  sharing ${SHARING}  control ${CONTROL}  depth ${DEPTH}  ${DURATION_S}s  lan ${LAN_IP}${TARGET:+  target ${TARGET}}${PRIOR:+ (prior)}  -> ${RUN_DIR}"

DDS="export ROS_DOMAIN_ID=6 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain id=\"any\"><General><Interfaces><NetworkInterface address=\"${LAN_IP}\"/></Interfaces></General></Domain></CycloneDDS>'"
DDS_FOXY="export ROS_DOMAIN_ID=6 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain id=\"any\"><General><NetworkInterfaceAddress>${LAN_IP}</NetworkInterfaceAddress></General></Domain></CycloneDDS>'"
in_it() {   # Foxy + RQS workspace; sparx_agency is mounted at /home/rooster/sparx_agency (main checkout)
  docker exec it bash -c "${DDS_FOXY}; source /opt/ros/foxy/setup.bash; source /home/rooster/workspace/install/setup.bash
    export PYTHONPATH=/home/rooster:\${PYTHONPATH:-}; exec $1"
}
in_dev() {  # Humble + DA3 + RQS interfaces; runs this checkout, which robotican_dev sees at the same path
  docker exec -w "${REPO_ROOT}" robotican_dev bash -c "${DDS}; source /opt/ros/humble/setup.bash
    source /opt/rooster_ws/install/setup.bash
    export PYTHONPATH=${REPO_ROOT}:\${PYTHONPATH:-}; exec $1"
}

fleet_venv="$(cd "$(dirname "${FLEET_PYTHON}")/.." && pwd)"
docker rm -f "${NODES_CONTAINER}" >/dev/null 2>&1 || true
docker run -d --rm --name "${NODES_CONTAINER}" --net=host --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e ROS_LOG_DIR="${RUN_DIR}/ros_log" -e PYTHONPATH \
  -v "${REPO_ROOT}:${REPO_ROOT}:ro" -v "${fleet_venv}:${fleet_venv}:ro" -v "${RUN_DIR}:${RUN_DIR}" \
  $([[ -d "${SCAN_DIR}" ]] && echo "-v ${SCAN_DIR}:${SCAN_DIR}:ro") \
  $([[ -n "${ZONES}" ]] && echo "-v ${ZONES}:${ZONES}:ro") \
  --entrypoint sleep "${NODES_IMAGE}" infinity >/dev/null
in_nodes() {
  docker exec -w "${REPO_ROOT}" "${NODES_CONTAINER}" bash -c "${DDS}; source /opt/ros/humble/setup.bash; exec $1"
}

PIDS=()
cleanup() {
  echo "[sphera] stopping: landing every drone"
  for d in "${DRONES[@]}"; do
    in_it "ros2 topic pub --once /${d}/cmd_nav std_msgs/String '{data: \"{\\\"action\\\": \\\"land\\\"}\"}'" \
      >/dev/null 2>&1 || true
  done
  docker exec "${NODES_CONTAINER}" pkill -INT -f sparx_agency.tasks.planning.falcon_fleet 2>/dev/null || true
  sleep 5   # the recorder closes its MP4s and the depth logger writes its last chunk
  docker exec robotican_dev pkill -INT -f "rooster_fleet_shim_node|rooster_frame_dir_publisher|rooster_depth_processor|frame_keeper.py" || true
  if [[ "${KEEP_FRAMES}" -eq 1 ]]; then
    sleep 3   # the keeper wakes every 2 s to see the stop
    mkdir -p "${RUN_DIR}/frames"
    for d in "${DRONES[@]}"; do
      docker cp "robotican_dev:/tmp/kept_${d}/." "${RUN_DIR}/frames/" >/dev/null 2>&1 || echo "[sphera] no frames kept for ${d}" >&2
      docker exec robotican_dev rm -r "/tmp/kept_${d}" 2>/dev/null || true
    done
  fi
  sleep 8   # the command units finish their landing sequences before they go
  docker exec robotican_dev pkill -INT -f "rooster_command_unit.py" || true
  docker exec it pkill -INT -f "rooster_ground_truth_localization|video_trigger.py" || true
  for pid in "${PIDS[@]}"; do kill "${pid}" 2>/dev/null || true; done
  docker stop "${NODES_CONTAINER}" >/dev/null 2>&1 || true
  "${FLEET_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.metrics "${RUN_DIR}" | tee "${RUN_DIR}/summary.json"
  if [[ "${RECORD}" -eq 1 ]]; then
    "${FLEET_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.voxel_video "${RUN_DIR}" \
      --title "sphera sharing ${SHARING}" || echo "[sphera] voxel video failed; see above" >&2
  fi
}
trap cleanup EXIT

if [[ -n "${ZONES}" ]]; then
  "${FLEET_PYTHON}" -m sparx_agency.tasks.planning.falcon_fleet.sphera_zones "${ZONES}" --spawn-commands \
    > "${RUN_DIR}/spawn_zones.sh"
  docker exec -i it bash -c "${DDS_FOXY}; source /opt/ros/foxy/setup.bash; source /home/rooster/workspace/install/setup.bash
    bash -s" < "${RUN_DIR}/spawn_zones.sh" > "${RUN_DIR}/spawn_zones.log" 2>&1   # it cannot see RUN_DIR
  spawned=$(grep -c "success=True" "${RUN_DIR}/spawn_zones.log" || true)
  expected=$(wc -l < "${RUN_DIR}/spawn_zones.sh")
  (( spawned == expected )) || { echo "[sphera] spawned ${spawned} of ${expected} zone objects; see spawn_zones.log" >&2; exit 1; }
  echo "[sphera] spawned ${spawned} zone objects"
fi

R=/home/rooster/sparx_agency/robots/ROBOTICAN
D=sparx_agency/robots/ROBOTICAN
for i in "${!DRONES[@]}"; do
  id="${DRONES[$i]}"; port=$((RTP_BASE_PORT + i + 1))
  in_it "python3 -m sparx_agency.robots.ROBOTICAN.rooster_ground_truth_localization --ros-args \
    -r __node:=rooster_gtl_${id} -p rooster_id:=${id}" > "${RUN_DIR}/${id}_gtl.log" 2>&1 & PIDS+=($!)
  in_it "python3 ${R}/video_trigger.py --drone-id ${id} --host-ip 127.0.0.1 --port ${port} --width 540 --height 360" \
    > "${RUN_DIR}/${id}_video_trigger.log" 2>&1 & PIDS+=($!)
  # This checkout's command unit (release_sticks), in robotican_dev; `it` only sees the main checkout.
  in_dev "python3 ${D}/adapters/rooster_command_unit.py --ros-args -r __node:=rooster_command_unit_${id} \
    -p rooster_id:=${id} -p target_ranger_m:=${HOLD_RANGER_M} -p max_ranger_m:=2.0" \
    > "${RUN_DIR}/${id}_command_unit.log" 2>&1 & PIDS+=($!)
  in_dev "python3 ${D}/rooster_frame_dir_publisher.py --rooster-id ${id} --port ${port} \
    --out-dir /tmp/frames_${id} --path-topic /${id}/rgb_frame_path" > "${RUN_DIR}/${id}_frames.log" 2>&1 & PIDS+=($!)
  if [[ "${KEEP_FRAMES}" -eq 1 ]]; then
    docker exec robotican_dev rm -rf "/tmp/kept_${id}" || true
    in_dev "python3 ${REPO_ROOT}/sparx_agency/tasks/planning/falcon_fleet/frame_keeper.py --src /tmp/frames_${id} \
      --dst /tmp/kept_${id} --prefix ${id}" > "${RUN_DIR}/${id}_frame_keeper.log" 2>&1 & PIDS+=($!)
  fi
  if [[ "${DEPTH}" == scan ]]; then
    in_nodes "${FLEET_PYTHON} -m sparx_agency.robots.ROBOTICAN.adapters.rooster_scan_depth_node --ros-args \
      -r __node:=rooster_scan_depth_${id} -p rooster_id:=${id} -p scan_dir:=${SCAN_DIR} \
      -p calib_yaml:=${FLEET_CALIB_YAML}" > "${RUN_DIR}/${id}_depth.log" 2>&1 & PIDS+=($!)
  else
    in_dev "python3 ${D}/rooster_depth_processor.py --ros-args -r __node:=rooster_depth_${id} \
      -p engine_path:=${DA3_ENGINE} -p config_yaml:=${CALIB_YAML} -p frame_path_topic:=/${id}/rgb_frame_path \
      -p camera_info_topic:=/${id}/da3_camera_info -p camera_info_mode:=base -p publish_depth_ros:=true -p metric_scale_divisor:=${DA3_SCALE_DIVISOR} \
      -p depth_topic:=/${id}/da3_depth -p depth_path_topic:=/${id}/depth_frame_path \
      -p depth_dir:=/tmp/depth_${id} -p max_depth_kept:=50" > "${RUN_DIR}/${id}_depth.log" 2>&1 & PIDS+=($!)
  fi
  in_dev "python3 -m sparx_agency.robots.ROBOTICAN.adapters.rooster_fleet_shim_node --ros-args \
    -r __node:=rooster_fleet_shim_${id} -p rooster_id:=${id} -p calib_yaml:=${FLEET_CALIB_YAML} \
    -p video_width:=$((RECORD * VIDEO_WIDTH)) -p control:=${CONTROL} -p hold_ranger_m:=${HOLD_RANGER_M} -p floor_margin_m:=${FLOOR_MARGIN_M}" \
    > "${RUN_DIR}/${id}_shim.log" 2>&1 & PIDS+=($!)
done

echo "[sphera] waiting for every drone's odometry, depth and camera info"
publishes() { in_nodes "ros2 topic info --no-daemon $1" 2>/dev/null | grep -q "Publisher count: [1-9]"; }
for _ in $(seq 1 60); do
  missing=""
  for d in "${DRONES[@]}"; do
    for t in odom front_depth/depth/image_raw front_depth/depth/camera_info; do
      publishes "/${d}/${t}" || missing+=" /${d}/${t}"
    done
  done
  [[ -z "${missing}" ]] && break
  for pid in "${PIDS[@]}"; do
    kill -0 "${pid}" 2>/dev/null || { echo "[sphera] a bridge process died; see ${RUN_DIR}/*.log" >&2; exit 1; }
  done
  sleep 2
done
[[ -z "${missing}" ]] || { echo "[sphera] no publisher on${missing}; see ${RUN_DIR}/*.log" >&2; exit 1; }

NODE_ARGS="-p config:=${CONFIG} -p run_dir:=${RUN_DIR} -p scan_dir:=${SCAN_DIR}${ZONES:+ -p zones_file:=${ZONES}}"
in_nodes "${FLEET_PYTHON} -m sparx_agency.tasks.planning.falcon_fleet.fleet_radio_node --ros-args \
  -r __node:=fleet_radio ${NODE_ARGS}" > "${RUN_DIR}/radio.log" 2>&1 & PIDS+=($!)
for d in "${DRONES[@]}"; do
  in_nodes "${FLEET_PYTHON} -m sparx_agency.tasks.planning.falcon_fleet.falcon_fleet_node --ros-args \
    -r __node:=falcon_fleet_${d} -p drone_id:=${d} -p sharing:=${SHARING_PARAM} ${NODE_ARGS}" \
    > "${RUN_DIR}/${d}.log" 2>&1 & PIDS+=($!)
done

if [[ "${RECORD}" -eq 1 ]]; then
  in_nodes "${FLEET_PYTHON} -m sparx_agency.tasks.planning.falcon_fleet.fleet_recorder_node --ros-args \
    -r __node:=fleet_recorder -p title:='sphera sharing ${SHARING}' -p side_camera:=false ${NODE_ARGS}" > "${RUN_DIR}/recorder.log" 2>&1 & PIDS+=($!)
  in_nodes "${FLEET_PYTHON} -m sparx_agency.tasks.planning.falcon_fleet.depth_logger_node --ros-args \
    -r __node:=fleet_depth_logger ${NODE_ARGS}" > "${RUN_DIR}/depth_logger.log" 2>&1 & PIDS+=($!)
fi

echo "[sphera] flying for ${DURATION_S}s (Ctrl-C ends early, lands and still summarizes)"
for ((flown_s = 0; flown_s < DURATION_S; flown_s++)); do
  stopped=$(find "${RUN_DIR}" -maxdepth 1 -name 'search_*.json' | wc -l)
  if (( stopped >= ${#DRONES[@]} )); then echo "[sphera] target found, every drone stopped after ${flown_s}s"; break; fi
  sleep 1
done
