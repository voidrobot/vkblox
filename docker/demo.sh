#!/usr/bin/env bash
# Unified Docker + target-board runner for Isaac Sim 6.2.0 nvblox baseline vs qublox A/B demos.
#
# Usage:
#   ./docker/demo.sh sim [--no-people] [--headless]
#   ./docker/demo.sh baseline [launch_arg:=value ...]
#   ./docker/demo.sh qublox --target <ssh-host> [--remote-root <path>] [--no-mask]
#   ./docker/demo.sh qublox --local [--no-mask]
#   ./docker/demo.sh down

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/compose.yaml"

allow_x11() {
  if command -v xhost >/dev/null 2>&1 && [[ -n "${DISPLAY:-}" ]]; then
    xhost +local:docker >/dev/null 2>&1 || true
  fi
}

usage() {
  cat <<'EOF'
qublox Isaac Sim 6.2.0 Baseline vs qublox Demo Runner

Commands:
  sim [--no-people] [--headless]
      Start Isaac Sim 6.2.0 and auto-load the NvBlox warehouse scene (Nova Carter + walking humans).

  baseline [key:=value ...]
      Start the upstream NVIDIA Isaac ROS nvblox baseline (people_segmentation + Nav2 + RViz2)
      inside qublox-isaac-ros:jazzy.

  qublox --target <ssh-host> [--remote-root <path>] [--no-mask]
      Start qublox_node on the remote target board via SSH (BatchMode=yes) and launch
      Nav2 (qublox_nav2) + semantic_label_conversion + RViz2 on the host Docker container.
      Default remote root: /home/arduino/workspace/qublox (override with --remote-root or QUBLOX_REMOTE_ROOT).

  qublox --local [--no-mask]
      Run both qublox_node and Nav2/RViz2 locally inside the host Docker container (no target board).

  down
      Stop and remove demo containers managed by docker/compose.yaml.
EOF
}

ensure_caches() {
  local sim_cache="${QUBLOX_SIM_CACHE_DIR:-${HOME}/.cache/qublox-isaac-sim}"
  local nv_cache="${QUBLOX_NV_CACHE_DIR:-${HOME}/.cache/qublox-nv-compute}"
  mkdir -p "${sim_cache}/cache" "${sim_cache}/kit" "${sim_cache}/computecache" "${nv_cache}"
  # Isaac Sim runs as non-root UID 1234 inside the container; allow write access to cache dirs.
  chmod a+rwX "${sim_cache}" "${sim_cache}/cache" "${sim_cache}/kit" "${sim_cache}/computecache" 2>/dev/null || true
}

cmd_sim() {
  allow_x11
  ensure_caches
  exec docker compose -f "${COMPOSE_FILE}" --profile sim run --rm \
    --entrypoint /isaac-sim/python.sh \
    isaac-sim /workspace/scripts/isaac_sim_nvblox_scene.py "$@"
}

cmd_baseline() {
  allow_x11
  ensure_caches
  local extra_args=("$@")
  exec docker compose -f "${COMPOSE_FILE}" --profile isaac-ros run --rm isaac-ros bash -c '
    set -eo pipefail
    source /opt/ros/jazzy/setup.bash
    colcon --log-base /tmp/log_baseline build \
      --base-paths /workspace/qublox/ros2/qublox_examples \
      --build-base /tmp/build_baseline --install-base /tmp/install_baseline \
      --cmake-args -DCMAKE_BUILD_TYPE=Release >/dev/null
    source /tmp/install_baseline/setup.bash
    exec ros2 launch qublox_examples isaac_sim_nvblox_baseline.launch.py "$@"
  ' _ "${extra_args[@]}"
}

cmd_qublox() {
  local target_host="${QUBLOX_TARGET_HOST:-}"
  local remote_root="${QUBLOX_REMOTE_ROOT:-/home/arduino/workspace/qublox}"
  local run_local="False"
  local enable_mask="True"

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

  # Prefer qublox-isaac-ros:jazzy when mask conversion is enabled and image exists; otherwise dev.
  local profile_args=()
  local service="dev"
  if [[ "${enable_mask}" == "True" ]] && docker image inspect qublox-isaac-ros:jazzy >/dev/null 2>&1; then
    profile_args=(--profile isaac-ros)
    service="isaac-ros"
  fi

  local remote_pid=""
  cleanup() {
    if [[ -n "${remote_pid:-}" ]]; then
      kill "${remote_pid}" 2>/dev/null || true
    fi
    if [[ -n "${target_host:-}" ]]; then
      ssh -o BatchMode=yes -o ConnectTimeout=5 "${target_host}" \
        "pkill -f 'qublox_node|isaac_sim_qublox_target.launch.py|front_cam_rgb_to_optical_tf' 2>/dev/null || true" \
        >/dev/null 2>&1 || true
    fi
  }
  trap cleanup EXIT INT TERM

  if [[ -n "${target_host}" ]]; then
    export QUBLOX_DDS_PROFILE="${QUBLOX_DDS_PROFILE:-fastdds_udp.xml}"
    echo "[demo] Starting qublox_node on target '${target_host}' (${remote_root}, DDS=${QUBLOX_DDS_PROFILE})..."
    ssh -tt -o BatchMode=yes -o ConnectTimeout=5 "${target_host}" \
      "source /opt/ros/jazzy/setup.bash && \
       source ${remote_root}/install_ros2/setup.bash && \
       export FASTRTPS_DEFAULT_PROFILES_FILE=${remote_root}/install_ros2/qublox_examples/share/qublox_examples/config/${QUBLOX_DDS_PROFILE} && \
       ros2 launch qublox_examples isaac_sim_qublox_target.launch.py" &
    remote_pid=$!
    sleep 2
  else
    export QUBLOX_DDS_PROFILE="${QUBLOX_DDS_PROFILE:-fastdds_local.xml}"
  fi

  echo "[demo] Starting host Nav2 + semantic mask + RViz2 in Docker service '${service}'..."
  docker compose -f "${COMPOSE_FILE}" "${profile_args[@]}" run --rm "${service}" bash -c '
    set -eo pipefail
    source /opt/ros/jazzy/setup.bash
    colcon --log-base /tmp/log_qublox build \
      --base-paths /workspace/qublox \
      --build-base /tmp/build_qublox --install-base /tmp/install_qublox \
      --cmake-args -DCMAKE_BUILD_TYPE=Release
    source /tmp/install_qublox/setup.bash
    exec ros2 launch qublox_examples isaac_sim_qublox_host.launch.py \
      run_local_qublox:="$1" \
      enable_semantic_mask:="$2"
  ' _ "${run_local}" "${enable_mask}"
}

cmd_down() {
  docker compose -f "${COMPOSE_FILE}" --profile isaac-ros --profile sim down --remove-orphans
}

case "${1:-help}" in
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
