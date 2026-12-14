#!/usr/bin/env bash
# Unified Docker + target-board runner for Isaac Sim 6.2.0 nvblox baseline vs qublox A/B demos.
#
# Persistent-container fast-iteration workflow:
#   1) ./docker/demo.sh up [--no-people] [--headless]   # Start persistent isaac-sim + isaac-ros containers
#   2) ./docker/demo.sh baseline [--reset] [--rebuild]  # Run nvblox baseline inside persistent isaac-ros
#   3) ./docker/demo.sh stop-ros                        # Stop ROS launch only (keep both containers alive)
#   4) ./docker/demo.sh reset-sim                       # Reset robot, humans & /clock to t=0 without restarting Sim
#   5) ./docker/demo.sh qublox --target ventuno-q [--reset] [--rebuild]
#   6) ./docker/demo.sh shell [isaac-ros|dev|isaac-sim] # Open interactive bash in a running container
#   7) ./docker/demo.sh down                            # Stop and remove all demo containers

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/compose.yaml"

allow_x11() {
  export DISPLAY="${DISPLAY:-:0}"
  if [[ -z "${XAUTHORITY:-}" && -f "${HOME}/.Xauthority" ]]; then
    export XAUTHORITY="${HOME}/.Xauthority"
  fi
  if command -v xhost >/dev/null 2>&1; then
    xhost +local:docker >/dev/null 2>&1 || true
  fi
}

usage() {
  cat <<'EOF'
qublox Isaac Sim 6.2.0 Baseline vs qublox Demo Runner

Persistent Workflow (recommended — avoids restarting Isaac Sim between runs):
  up [--no-people] [--headless]
      Start persistent isaac-sim and isaac-ros containers in the background.
      Isaac Sim loads the NvBlox warehouse scene once and stays ready for resets.

  reset-sim
      Reset the running Isaac Sim scene (robot pose, walking humans, and /clock -> 0)
      via SIGUSR1 (stop -> play) without restarting the Isaac Sim container.

  stop-ros [--target <ssh-host>]
      Stop running ROS 2 launch / RViz2 / Nav2 / nvblox / qublox processes inside the
      persistent ROS container (and optionally on the target board) without stopping containers.

  baseline [--reset] [--rebuild] [key:=value ...]
      Run upstream NVIDIA Isaac ROS nvblox baseline (people_segmentation + Nav2 + RViz2)
      inside the persistent isaac-ros container (starts it automatically if not running).
      --reset   : run stop-ros + reset-sim before launching.
      --rebuild : force colcon rebuild of qublox_examples (skipped if already built).

  qublox (--target <ssh-host> | --local) [--remote-root <path>] [--no-mask] [--reset] [--rebuild]
      Run qublox (target board or host-local) + Nav2 + semantic mask + RViz2 inside the
      persistent ROS container (starts it automatically if not running).
      --reset   : run stop-ros + reset-sim before launching.
      --rebuild : force colcon rebuild of qublox workspace (skipped if already built).

  shell [isaac-ros|dev|isaac-sim]
      Open an interactive bash shell inside a running persistent container (default: isaac-ros).

Standalone / Teardown:
  sim [--no-people] [--headless]
      Start Isaac Sim 6.2.0 in the foreground (legacy single-run mode).

  down
      Stop and remove all demo containers managed by docker/compose.yaml.
EOF
}

ensure_caches() {
  local sim_cache="${QUBLOX_SIM_CACHE_DIR:-${HOME}/.cache/qublox-isaac-sim}"
  local nv_cache="${QUBLOX_NV_CACHE_DIR:-${HOME}/.cache/qublox-nv-compute}"
  mkdir -p "${sim_cache}/cache" "${sim_cache}/kit" "${sim_cache}/computecache" "${nv_cache}"
  # Isaac Sim runs as non-root UID 1234 inside the container; allow write access to cache dirs.
  chmod a+rwX "${sim_cache}" "${sim_cache}/cache" "${sim_cache}/kit" "${sim_cache}/computecache" 2>/dev/null || true
}

get_service_cid() {
  local service="$1"
  docker compose -f "${COMPOSE_FILE}" --profile isaac-ros --profile sim ps -q "${service}" 2>/dev/null | head -n1 || true
}

ensure_ros_container() {
  local service="$1"
  local profile_args=()
  if [[ "${service}" == "isaac-ros" ]]; then
    profile_args=(--profile isaac-ros)
  fi
  local cid
  cid="$(get_service_cid "${service}")"
  if [[ -z "${cid}" ]]; then
    echo "[demo] Starting persistent ROS container '${service}' (DDS=${QUBLOX_DDS_PROFILE:-fastdds_udp.xml})..."
    docker compose -f "${COMPOSE_FILE}" "${profile_args[@]}" up -d "${service}" >/dev/null
    cid="$(get_service_cid "${service}")"
  fi
  echo "${cid}"
}

stop_ros_on_target() {
  local target_host="$1"
  if [[ -z "${target_host}" ]]; then
    return 0
  fi
  ssh -o BatchMode=yes -o ConnectTimeout=5 "${target_host}" \
    "pkill -f '[q]ublox_node|[i]saac_sim_qublox_target.launch.py|[f]ront_cam_rgb_to_optical_tf' 2>/dev/null || true" \
    </dev/null >/dev/null 2>&1 || true
}

stop_ros_in_container() {
  local service="$1"
  local cid
  cid="$(get_service_cid "${service}")"
  if [[ -z "${cid}" ]]; then
    return 0
  fi
  # Bracketed first characters prevent pkill -f from matching its own parent bash -c command line.
  docker exec "${cid}" bash -c '
    PAT="[r]os2 launch|[r]viz2|[c]omponent_container|[n]vblox_node|[q]ublox_node|[b]t_navigator|[c]ontroller_server|[p]lanner_server|[b]ehavior_server|[s]moother_server|[w]aypoint_follower|[v]elocity_smoother|[c]ollision_monitor|[d]ocking_server|[l]ifecycle_manager|[s]tatic_transform_publisher|[s]emantic_label_conversion"
    pkill -INT -f "${PAT}" 2>/dev/null || true
    sleep 1
    pkill -TERM -f "${PAT}" 2>/dev/null || true
    sleep 1
    pkill -KILL -f "${PAT}" 2>/dev/null || true
  ' >/dev/null 2>&1 || true
}

cmd_up() {
  allow_x11
  ensure_caches
  local sim_args=("$@")

  local ros_service="isaac-ros"
  local ros_profile=(--profile isaac-ros)
  if ! docker image inspect qublox-isaac-ros:jazzy >/dev/null 2>&1; then
    ros_service="dev"
    ros_profile=()
  fi

  echo "[demo] Starting persistent containers: isaac-sim + ${ros_service} (DISPLAY=${DISPLAY}, DDS=${QUBLOX_DDS_PROFILE:-fastdds_udp.xml})..."
  docker compose -f "${COMPOSE_FILE}" "${ros_profile[@]}" up -d "${ros_service}"

  local sim_cid
  sim_cid="$(get_service_cid isaac-sim)"
  if [[ -n "${sim_cid}" ]]; then
    echo "[demo] isaac-sim is already running (${sim_cid:0:12}). Use './docker/demo.sh reset-sim' to reset scene."
  elif [[ ${#sim_args[@]} -eq 0 ]]; then
    docker compose -f "${COMPOSE_FILE}" --profile sim up -d isaac-sim
  else
    # Pass optional flags (--no-people / --headless) via temporary compose override
    local args_json=""
    local a
    for a in "${sim_args[@]}"; do
      args_json+="${args_json:+, }\"${a}\""
    done
    local tmp_override
    tmp_override="$(mktemp /tmp/qublox_sim_override.XXXXXX.yaml)"
    printf 'services:\n  isaac-sim:\n    command: [%s]\n' "${args_json}" > "${tmp_override}"
    docker compose -f "${COMPOSE_FILE}" -f "${tmp_override}" --profile sim up -d isaac-sim
    rm -f "${tmp_override}"
  fi

  echo "[demo] Persistent containers are up. Check Isaac Sim readiness with:"
  echo "       docker compose -f ${COMPOSE_FILE} --profile sim logs -f isaac-sim"
}

cmd_reset_sim() {
  local sim_cid
  sim_cid="$(get_service_cid isaac-sim)"
  if [[ -z "${sim_cid}" ]]; then
    # Fallback: detect standalone 'demo.sh sim' container
    sim_cid="$(docker ps -q --filter ancestor=nvcr.io/nvidia/isaac-sim:6.2.0 | head -n1 || true)"
  fi
  if [[ -z "${sim_cid}" ]]; then
    echo "Error: no running isaac-sim container found. Start it first with './docker/demo.sh up'." >&2
    exit 1
  fi

  local pid
  pid="$(docker exec "${sim_cid}" cat /tmp/qublox_sim.pid 2>/dev/null | tr -d '[:space:]' || true)"
  if [[ -z "${pid}" ]]; then
    echo "Error: Isaac Sim scene is still loading (/tmp/qublox_sim.pid not ready yet)." >&2
    exit 1
  fi

  local prev_seq
  prev_seq="$(docker exec "${sim_cid}" cat /tmp/qublox_sim_reset.seq 2>/dev/null | tr -d '[:space:]' || echo 0)"
  echo "[demo] Sending SIGUSR1 to Isaac Sim (pid=${pid}, seq=${prev_seq}) for stop -> play reset..."
  docker exec "${sim_cid}" kill -USR1 "${pid}"

  local deadline=$((SECONDS + 15))
  while (( SECONDS < deadline )); do
    local cur_seq
    cur_seq="$(docker exec "${sim_cid}" cat /tmp/qublox_sim_reset.seq 2>/dev/null | tr -d '[:space:]' || echo "${prev_seq}")"
    if [[ "${cur_seq}" != "${prev_seq}" ]]; then
      echo "[demo] Isaac Sim reset #${cur_seq} complete (robot, humans, and /clock restored to t=0)."
      return 0
    fi
    sleep 0.2
  done

  echo "Error: timed out waiting for Isaac Sim reset confirmation." >&2
  exit 1
}

cmd_stop_ros() {
  local target_host="${QUBLOX_TARGET_HOST:-}"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --target)
        target_host="${2:?Missing SSH host after --target}"
        shift 2
        ;;
      *)
        echo "Unknown option for stop-ros: $1" >&2
        exit 2
        ;;
    esac
  done

  echo "[demo] Stopping ROS 2 processes inside persistent containers (keeping containers alive)..."
  stop_ros_in_container isaac-ros
  stop_ros_in_container dev

  if [[ -n "${target_host}" ]]; then
    echo "[demo] Stopping remote qublox_node on '${target_host}'..."
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${target_host}" \
      "pkill -f 'qublox_node|isaac_sim_qublox_target.launch.py|front_cam_rgb_to_optical_tf' 2>/dev/null || true" \
      >/dev/null 2>&1 || true
  fi
  echo "[demo] ROS 2 processes stopped."
}

cmd_sim() {
  allow_x11
  ensure_caches
  exec docker compose -f "${COMPOSE_FILE}" --profile sim run --rm isaac-sim "$@"
}

cmd_baseline() {
  allow_x11
  ensure_caches
  local do_reset="False"
  local do_rebuild="False"
  local extra_args=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --reset)
        do_reset="True"
        shift
        ;;
      --rebuild)
        do_rebuild="True"
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        extra_args+=("$1")
        shift
        ;;
    esac
  done

  local cid
  cid="$(ensure_ros_container isaac-ros)"

  if [[ "${do_reset}" == "True" ]]; then
    stop_ros_in_container isaac-ros
    cmd_reset_sim
  fi

  cleanup_baseline() {
    stop_ros_in_container isaac-ros
  }
  trap cleanup_baseline INT TERM

  local tty_flags=()
  if [[ -t 0 && -t 1 ]]; then
    tty_flags=(-it)
  fi

  echo "[demo] Launching nvblox baseline inside persistent container '${cid:0:12}'..."
  docker exec "${tty_flags[@]}" -e DISPLAY="${DISPLAY}" "${cid}" bash -c '
    set -eo pipefail
    do_rebuild="$1"
    shift
    source /opt/ros/jazzy/setup.bash
    if [[ "${do_rebuild}" == "True" || ! -f /tmp/install_baseline/setup.bash ]]; then
      echo "[demo] Building qublox_examples for baseline..."
      colcon --log-base /tmp/log_baseline build \
        --base-paths /workspace/qublox/ros2/qublox_examples \
        --build-base /tmp/build_baseline --install-base /tmp/install_baseline \
        --cmake-args -DCMAKE_BUILD_TYPE=Release >/dev/null
    fi
    source /tmp/install_baseline/setup.bash
    exec ros2 launch qublox_examples isaac_sim_nvblox_baseline.launch.py "$@"
  ' _ "${do_rebuild}" "${extra_args[@]}"
}

cmd_qublox() {
  local target_host="${QUBLOX_TARGET_HOST:-}"
  local remote_root="${QUBLOX_REMOTE_ROOT:-/home/arduino/workspace/qublox}"
  local run_local="False"
  local enable_mask="True"
  local do_reset="False"
  local do_rebuild="False"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --target)
        target_host="${2:?Missing SSH host after --target}"
        run_local="False"
        shift 2
        ;;
      --remote-root)
        remote_root="${2:?Missing path after --remote-root}"
        shift 2
        ;;
      --local)
        run_local="True"
        target_host=""
        shift
        ;;
      --no-mask)
        enable_mask="False"
        shift
        ;;
      --reset)
        do_reset="True"
        shift
        ;;
      --rebuild)
        do_rebuild="True"
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        echo "Unknown option for qublox: $1" >&2
        usage >&2
        exit 2
        ;;
    esac
  done

  if [[ "${run_local}" == "False" && -z "${target_host}" ]]; then
    echo "Error: specify either --target <ssh-host> (or QUBLOX_TARGET_HOST) or --local." >&2
    exit 2
  fi

  allow_x11
  ensure_caches

  local service="dev"
  if [[ "${enable_mask}" == "True" ]] && docker image inspect qublox-isaac-ros:jazzy >/dev/null 2>&1; then
    service="isaac-ros"
  fi

  local cid
  cid="$(ensure_ros_container "${service}")"

  if [[ "${do_reset}" == "True" ]]; then
    stop_ros_in_container "${service}"
    if [[ -n "${target_host}" ]]; then
      ssh -o BatchMode=yes -o ConnectTimeout=5 "${target_host}" \
        "pkill -f 'qublox_node|isaac_sim_qublox_target.launch.py|front_cam_rgb_to_optical_tf' 2>/dev/null || true" \
        >/dev/null 2>&1 || true
    fi
    cmd_reset_sim
  fi

  local remote_pid=""
  cleanup_qublox() {
    stop_ros_in_container "${service}"
    if [[ -n "${remote_pid:-}" ]]; then
      kill "${remote_pid}" 2>/dev/null || true
    fi
    if [[ -n "${target_host:-}" ]]; then
      ssh -o BatchMode=yes -o ConnectTimeout=5 "${target_host}" \
        "pkill -f 'qublox_node|isaac_sim_qublox_target.launch.py|front_cam_rgb_to_optical_tf' 2>/dev/null || true" \
        >/dev/null 2>&1 || true
    fi
  }
  trap cleanup_qublox EXIT INT TERM

  if [[ -n "${target_host}" ]]; then
    local dds_profile="${QUBLOX_DDS_PROFILE:-fastdds_udp.xml}"
    echo "[demo] Starting qublox_node on target '${target_host}' (${remote_root}, DDS=${dds_profile})..."
    ssh -T -o BatchMode=yes -o ConnectTimeout=5 "${target_host}" \
      "source /opt/ros/jazzy/setup.bash && \
       source ${remote_root}/install_ros2/setup.bash && \
       export FASTRTPS_DEFAULT_PROFILES_FILE=${remote_root}/install_ros2/qublox_examples/share/qublox_examples/config/${dds_profile} && \
       ros2 launch qublox_examples isaac_sim_qublox_target.launch.py" </dev/null &
    remote_pid=$!
    sleep 2
  fi

  local tty_flags=()
  if [[ -t 0 && -t 1 ]]; then
    tty_flags=(-it)
  fi

  echo "[demo] Starting host Nav2 + semantic mask + RViz2 in persistent container '${service}' (${cid:0:12})..."
  docker exec "${tty_flags[@]}" -e DISPLAY="${DISPLAY}" "${cid}" bash -c '
    set -eo pipefail
    run_local="$1"
    enable_mask="$2"
    do_rebuild="$3"
    source /opt/ros/jazzy/setup.bash
    if [[ "${do_rebuild}" == "True" || ! -f /tmp/install_qublox/setup.bash ]]; then
      echo "[demo] Building qublox workspace..."
      colcon --log-base /tmp/log_qublox build \
        --base-paths /workspace/qublox \
        --build-base /tmp/build_qublox --install-base /tmp/install_qublox \
        --cmake-args -DCMAKE_BUILD_TYPE=Release
    fi
    source /tmp/install_qublox/setup.bash
    exec ros2 launch qublox_examples isaac_sim_qublox_host.launch.py \
      run_local_qublox:="${run_local}" \
      enable_semantic_mask:="${enable_mask}"
  ' _ "${run_local}" "${enable_mask}" "${do_rebuild}"
}

cmd_shell() {
  local service="${1:-isaac-ros}"
  local cid
  cid="$(get_service_cid "${service}")"
  if [[ -z "${cid}" ]]; then
    echo "Error: container '${service}' is not running. Start it with './docker/demo.sh up'." >&2
    exit 1
  fi
  exec docker exec -it "${cid}" bash
}

cmd_down() {
  docker compose -f "${COMPOSE_FILE}" --profile isaac-ros --profile sim down --remove-orphans
}

case "${1:-help}" in
  up)
    shift
    cmd_up "$@"
    ;;
  reset-sim)
    shift
    cmd_reset_sim "$@"
    ;;
  stop-ros)
    shift
    cmd_stop_ros "$@"
    ;;
  sim)
    shift
    cmd_sim "$@"
    ;;
  baseline)
    shift
    cmd_baseline "$@"
    ;;
  qublox)
    shift
    cmd_qublox "$@"
    ;;
  shell)
    shift
    cmd_shell "$@"
    ;;
  down)
    cmd_down
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    echo "Unknown command: $1" >&2
    usage >&2
    exit 2
    ;;
esac
