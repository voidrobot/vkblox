#!/usr/bin/env bash
# Unified Docker + target-board runner for Isaac Sim 6.2.0 nvblox baseline vs vkblox A/B demos.
#
# Persistent-container fast-iteration workflow:
#   1) ./docker/demo.sh up [--no-people] [--headless]   # Start persistent isaac-sim + isaac-ros containers
#   2) ./docker/demo.sh baseline [--reset] [--rebuild]  # Run nvblox baseline inside persistent isaac-ros
#   3) ./docker/demo.sh stop-ros                        # Stop ROS launch only (keep both containers alive)
#   4) ./docker/demo.sh reset-sim                       # Reset robot, humans & /clock to t=0 without restarting Sim
#   5) ./docker/demo.sh vkblox --target ventuno-q [--reset] [--rebuild]
#   6) ./docker/demo.sh full-stack --target ventuno-q [--reset] [--no-rviz]
#   7) ./docker/demo.sh shell [isaac-ros|dev|isaac-sim] # Open interactive bash in a running container
#   8) ./docker/demo.sh down                            # Stop and remove all demo containers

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
vkblox Isaac Sim 6.2.0 Baseline vs vkblox Demo Runner

Persistent Workflow (recommended — avoids restarting Isaac Sim between runs):
  up [--no-people] [--headless]
      Start persistent isaac-sim and isaac-ros containers in the background.
      Isaac Sim loads the NvBlox warehouse scene once and stays ready for resets.

  reset-sim
      Reset the running Isaac Sim scene (robot pose, walking humans, and /clock -> 0)
      via SIGUSR1 (stop -> play) without restarting the Isaac Sim container.

  stop-ros [--target <ssh-host>]
      Stop running ROS 2 launch / RViz2 / Nav2 / nvblox / vkblox processes inside the
      persistent ROS container (and optionally on the target board) without stopping containers.

  baseline [--reset] [--rebuild] [key:=value ...]
      Run upstream NVIDIA Isaac ROS nvblox baseline (people_segmentation + Nav2 + RViz2)
      inside the persistent isaac-ros container (starts it automatically if not running).
      --reset   : run stop-ros + reset-sim before launching.
      --rebuild : force colcon rebuild of vkblox_examples (skipped if already built).

  vkblox (--target <ssh-host> | --local) [--remote-root <path>] [--no-mask] [--reset] [--rebuild]
      Run vkblox (target board or host-local) + Nav2 + semantic mask + RViz2 inside the
      persistent ROS container (starts it automatically if not running).
      --reset   : run stop-ros + reset-sim before launching.
      --rebuild : force colcon rebuild of vkblox workspace (skipped if already built).

  full-stack --target <ssh-host> [--remote-root <path>] [--reset] [--no-rviz] [--x11-forward]
             [--seg-backend <qrb_ros|onnx|passthrough_empty>] [--model-path <path>]
             [--launch-qrb-inference]
      Run the entire robotics stack (ventuno_q_segmentation + vkblox_node + Nav2 + RViz2)
      natively on the target board without any host ROS container. Host runs only Isaac Sim.
      --x11-forward : forward target RViz2 window to host display via ssh -Y (useful when no
                      HDMI monitor is attached to the target board).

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
  local sim_cache="${VKBLOX_SIM_CACHE_DIR:-${HOME}/.cache/vkblox-isaac-sim}"
  local nv_cache="${VKBLOX_NV_CACHE_DIR:-${HOME}/.cache/vkblox-nv-compute}"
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
    echo "[demo] Starting persistent ROS container '${service}' (DDS=${VKBLOX_DDS_PROFILE:-fastdds_udp.xml})..." >&2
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
    "PAT='[v]kblox_node|[i]saac_sim_vkblox_target.launch.py|[v]entuno_q_full_stack.launch.py|[f]ront_cam_rgb_to_optical_tf|[m]ap_to_odom_static_tf|[s]egmentation_node|[c]omponent_container|[r]viz2|[b]t_navigator|[c]ontroller_server|[p]lanner_server|[b]ehavior_server|[s]moother_server|[w]aypoint_follower|[v]elocity_smoother|[c]ollision_monitor|[d]ocking_server|[l]ifecycle_manager'; pkill -TERM -f \"\${PAT}\" 2>/dev/null || true; sleep 1; pkill -KILL -f \"\${PAT}\" 2>/dev/null || true" \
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
    PAT="[r]os2 launch|[r]viz2|[c]omponent_container|[n]vblox_node|[v]kblox_node|[b]t_navigator|[c]ontroller_server|[p]lanner_server|[b]ehavior_server|[s]moother_server|[w]aypoint_follower|[v]elocity_smoother|[c]ollision_monitor|[d]ocking_server|[l]ifecycle_manager|[s]tatic_transform_publisher|[s]emantic_label_conversion"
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
  if ! docker image inspect vkblox-isaac-ros:jazzy >/dev/null 2>&1; then
    ros_service="dev"
    ros_profile=()
  fi

  echo "[demo] Starting persistent containers: isaac-sim + ${ros_service} (DISPLAY=${DISPLAY}, DDS=${VKBLOX_DDS_PROFILE:-fastdds_udp.xml})..."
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
    tmp_override="$(mktemp /tmp/vkblox_sim_override.XXXXXX.yaml)"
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
  pid="$(docker exec "${sim_cid}" cat /tmp/vkblox_sim.pid 2>/dev/null | tr -d '[:space:]' || true)"
  if [[ -z "${pid}" ]]; then
    echo "Error: Isaac Sim scene is still loading (/tmp/vkblox_sim.pid not ready yet)." >&2
    exit 1
  fi

  local prev_seq
  prev_seq="$(docker exec "${sim_cid}" cat /tmp/vkblox_sim_reset.seq 2>/dev/null | tr -d '[:space:]' || echo 0)"
  echo "[demo] Sending SIGUSR1 to Isaac Sim (pid=${pid}, seq=${prev_seq}) for stop -> play reset..."
  docker exec "${sim_cid}" kill -USR1 "${pid}"

  local deadline=$((SECONDS + 15))
  while (( SECONDS < deadline )); do
    local cur_seq
    cur_seq="$(docker exec "${sim_cid}" cat /tmp/vkblox_sim_reset.seq 2>/dev/null | tr -d '[:space:]' || echo "${prev_seq}")"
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
  local target_host="${VKBLOX_TARGET_HOST:-}"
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
    echo "[demo] Stopping remote vkblox_node on '${target_host}'..."
    stop_ros_on_target "${target_host}"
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
      echo "[demo] Building vkblox_examples for baseline..."
      colcon --log-base /tmp/log_baseline build \
        --base-paths /workspace/vkblox/ros2/vkblox_examples \
        --build-base /tmp/build_baseline --install-base /tmp/install_baseline \
        --cmake-args -DCMAKE_BUILD_TYPE=Release >/dev/null
    fi
    source /tmp/install_baseline/setup.bash
    exec ros2 launch vkblox_examples isaac_sim_nvblox_baseline.launch.py "$@"
  ' _ "${do_rebuild}" "${extra_args[@]}"
}

cmd_vkblox() {
  local target_host="${VKBLOX_TARGET_HOST:-}"
  local remote_root="${VKBLOX_REMOTE_ROOT:-/home/arduino/workspace/vkblox}"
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
        echo "Unknown option for vkblox: $1" >&2
        usage >&2
        exit 2
        ;;
    esac
  done

  if [[ "${run_local}" == "False" && -z "${target_host}" ]]; then
    echo "Error: specify either --target <ssh-host> (or VKBLOX_TARGET_HOST) or --local." >&2
    exit 2
  fi

  allow_x11
  ensure_caches

  local service="dev"
  if [[ "${enable_mask}" == "True" ]] && docker image inspect vkblox-isaac-ros:jazzy >/dev/null 2>&1; then
    service="isaac-ros"
  fi

  local cid
  cid="$(ensure_ros_container "${service}")"

  if [[ "${do_reset}" == "True" ]]; then
    stop_ros_in_container "${service}"
    if [[ -n "${target_host}" ]]; then
      stop_ros_on_target "${target_host}"
    fi
    cmd_reset_sim
  fi

  # Script-level state so the EXIT trap remains valid after cmd_vkblox returns under set -u.
  _VKBLOX_CLEANUP_DONE="0"
  _VKBLOX_CLEANUP_SERVICE="${service}"
  _VKBLOX_CLEANUP_REMOTE_PID=""
  _VKBLOX_CLEANUP_TARGET_HOST="${target_host}"
  cleanup_vkblox() {
    if [[ "${_VKBLOX_CLEANUP_DONE:-0}" == "1" ]]; then
      return 0
    fi
    _VKBLOX_CLEANUP_DONE="1"
    if [[ -n "${_VKBLOX_CLEANUP_SERVICE:-}" ]]; then
      stop_ros_in_container "${_VKBLOX_CLEANUP_SERVICE}"
    fi
    if [[ -n "${_VKBLOX_CLEANUP_REMOTE_PID:-}" ]]; then
      kill "${_VKBLOX_CLEANUP_REMOTE_PID}" 2>/dev/null || true
    fi
    if [[ -n "${_VKBLOX_CLEANUP_TARGET_HOST:-}" ]]; then
      stop_ros_on_target "${_VKBLOX_CLEANUP_TARGET_HOST}"
    fi
  }
  trap cleanup_vkblox EXIT INT TERM

  if [[ -n "${target_host}" ]]; then
    local dds_profile="${VKBLOX_DDS_PROFILE:-fastdds_udp.xml}"
    echo "[demo] Starting vkblox_node on target '${target_host}' (${remote_root}, DDS=${dds_profile})..."
    ssh -T -o BatchMode=yes -o ConnectTimeout=5 "${target_host}" \
      "source /opt/ros/jazzy/setup.bash && \
       source ${remote_root}/install_ros2/setup.bash && \
       export FASTRTPS_DEFAULT_PROFILES_FILE=${remote_root}/install_ros2/vkblox_examples/share/vkblox_examples/config/${dds_profile} && \
       ros2 launch vkblox_examples isaac_sim_vkblox_target.launch.py" </dev/null &
    _VKBLOX_CLEANUP_REMOTE_PID=$!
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
    if [[ "${do_rebuild}" == "True" || ! -f /tmp/install_vkblox/setup.bash ]]; then
      echo "[demo] Building vkblox workspace..."
      colcon --log-base /tmp/log_vkblox build \
        --base-paths /workspace/vkblox \
        --build-base /tmp/build_vkblox --install-base /tmp/install_vkblox \
        --cmake-args -DCMAKE_BUILD_TYPE=Release
    fi
    source /tmp/install_vkblox/setup.bash
    exec ros2 launch vkblox_examples isaac_sim_vkblox_host.launch.py \
      run_local_vkblox:="${run_local}" \
      enable_semantic_mask:="${enable_mask}"
  ' _ "${run_local}" "${enable_mask}" "${do_rebuild}"
}

cmd_full_stack() {
  local target_host="${VKBLOX_TARGET_HOST:-}"
  local remote_root="${VKBLOX_REMOTE_ROOT:-/home/arduino/workspace/vkblox}"
  local do_reset="False"
  local enable_rviz="True"
  local x11_forward="False"
  local seg_backend="tflite_qnn"
  local model_path="/home/arduino/models/yolov8n-seg-int8.tflite"
  local launch_qrb="False"
  local extra_args=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --target)
        target_host="${2:?Missing SSH host after --target}"
        shift 2
        ;;
      --remote-root)
        remote_root="${2:?Missing path after --remote-root}"
        shift 2
        ;;
      --reset)
        do_reset="True"
        shift
        ;;
      --no-rviz)
        enable_rviz="False"
        shift
        ;;
      --x11-forward)
        x11_forward="True"
        shift
        ;;
      --seg-backend)
        seg_backend="${2:?Missing backend after --seg-backend}"
        shift 2
        ;;
      --model-path)
        model_path="${2:?Missing path after --model-path}"
        shift 2
        ;;
      --launch-qrb-inference)
        launch_qrb="True"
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

  if [[ -z "${target_host}" ]]; then
    echo "Error: specify --target <ssh-host> (or VKBLOX_TARGET_HOST) for full-stack mode." >&2
    exit 2
  fi

  if [[ "${do_reset}" == "True" ]]; then
    stop_ros_on_target "${target_host}"
    cmd_reset_sim
  fi

  _FULL_STACK_CLEANUP_DONE="0"
  _FULL_STACK_TARGET_HOST="${target_host}"
  cleanup_full_stack() {
    if [[ "${_FULL_STACK_CLEANUP_DONE:-0}" == "1" ]]; then
      return 0
    fi
    _FULL_STACK_CLEANUP_DONE="1"
    if [[ -n "${_FULL_STACK_TARGET_HOST:-}" ]]; then
      stop_ros_on_target "${_FULL_STACK_TARGET_HOST}"
    fi
  }
  trap cleanup_full_stack EXIT INT TERM

  local dds_profile="${VKBLOX_DDS_PROFILE:-fastdds_udp.xml}"
  local launch_args=(
    "rviz:=${enable_rviz}"
    "seg_backend:=${seg_backend}"
    "launch_qrb_inference:=${launch_qrb}"
  )
  if [[ -n "${model_path}" ]]; then
    launch_args+=("seg_model_path:=${model_path}")
  fi
  if [[ ${#extra_args[@]} -gt 0 ]]; then
    launch_args+=("${extra_args[@]}")
  fi

  local ssh_flags=(-T -o BatchMode=yes -o ConnectTimeout=5)
  local display_setup='export XDG_RUNTIME_DIR="/run/user/$(id -u)" && export DISPLAY="${DISPLAY:-:0}" && export XAUTHORITY="$(find /run/user/$(id -u) -maxdepth 1 -name .mutter-Xwaylandauth.\* 2>/dev/null | head -n1)"'
  if [[ "${x11_forward}" == "True" ]]; then
    allow_x11
    ssh_flags=(-Y -T -o BatchMode=yes -o ConnectTimeout=5)
    display_setup="export LIBGL_ALWAYS_INDIRECT=0"
  fi

  echo "[demo] Starting onboard full-stack on target '${target_host}' (${remote_root}, DDS=${dds_profile}, host ROS container=NONE)..."
  ssh "${ssh_flags[@]}" "${target_host}" \
    "${display_setup} && \
     source /opt/ros/jazzy/setup.bash && \
     source ${remote_root}/install_ros2/setup.bash && \
     export FASTRTPS_DEFAULT_PROFILES_FILE=${remote_root}/install_ros2/vkblox_examples/share/vkblox_examples/config/${dds_profile} && \
     exec ros2 launch vkblox_examples ventuno_q_full_stack.launch.py ${launch_args[*]}" </dev/null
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
  vkblox)
    shift
    cmd_vkblox "$@"
    ;;
  full-stack)
    shift
    cmd_full_stack "$@"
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
