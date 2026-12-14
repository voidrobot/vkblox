#!/usr/bin/env bash
# Deterministic rosbag replay runner for quantitative nvblox vs qublox A/B benchmarking.
# Isolates playback on ROS_DOMAIN_ID=42 so a running persistent isaac-sim container never conflicts.
#
# Usage:
#   ./qublox/tools/ab_benchmark/run_ab_replay.sh \
#       --bag <host_bag_dir> --backend <nvblox|qublox> [--target <ssh-host>] \
#       [--rate 1.0] --out <host_out_dir>

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${REPO_ROOT}/docker/compose.yaml"

BAG_DIR=""
BACKEND=""
TARGET_HOST=""
REMOTE_ROOT="${QUBLOX_REMOTE_ROOT:-/home/arduino/workspace/qublox}"
RATE="1.0"
DURATION_S="0"
OUT_DIR=""
DOMAIN_ID="${AB_ROS_DOMAIN_ID:-42}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bag) BAG_DIR="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --target) TARGET_HOST="$2"; shift 2 ;;
    --remote-root) REMOTE_ROOT="$2"; shift 2 ;;
    --rate) RATE="$2"; shift 2 ;;
    --duration) DURATION_S="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --domain-id) DOMAIN_ID="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${BAG_DIR}" || -z "${BACKEND}" || -z "${OUT_DIR}" ]]; then
  echo "Usage: $0 --bag <dir> --backend <nvblox|qublox> [--target <ssh-host>] [--rate 1.0] --out <dir>" >&2
  exit 2
fi

BAG_ABS="$(cd "${BAG_DIR}" && pwd)"
mkdir -p "${OUT_DIR}"
OUT_ABS="$(cd "${OUT_DIR}" && pwd)"

CID="$(docker compose -f "${COMPOSE_FILE}" --profile isaac-ros ps -q isaac-ros 2>/dev/null | head -n1 || true)"
if [[ -z "${CID}" ]]; then
  echo "[ab-replay] Starting persistent isaac-ros container..."
  docker compose -f "${COMPOSE_FILE}" --profile isaac-ros up -d isaac-ros >/dev/null
  CID="$(docker compose -f "${COMPOSE_FILE}" --profile isaac-ros ps -q isaac-ros | head -n1)"
fi

docker cp "${SCRIPT_DIR}/record_ab_outputs.py" "${CID}:/tmp/record_ab_outputs.py"
docker exec "${CID}" rm -rf /tmp/ab_replay_out
BAG_TAG="$(basename "${BAG_ABS}"):$(du -sb "${BAG_ABS}" | awk '{print $1}')"
CUR_TAG="$(docker exec "${CID}" cat /tmp/ab_replay_bag.tag 2>/dev/null || true)"
if [[ "${CUR_TAG}" != "${BAG_TAG}" ]]; then
  docker exec "${CID}" rm -rf /tmp/ab_replay_bag
  docker cp "${BAG_ABS}" "${CID}:/tmp/ab_replay_bag"
  docker exec "${CID}" bash -c "echo '${BAG_TAG}' > /tmp/ab_replay_bag.tag"
fi

REMOTE_PID=""
NODE_PID=""
REC_PID=""
cleanup() {
  if [[ -n "${REC_PID:-}" ]]; then
    kill -INT "${REC_PID}" 2>/dev/null || true
    wait "${REC_PID}" 2>/dev/null || true
  fi
  docker exec "${CID}" bash -c 'pkill -INT -f "record_ab_outputs.py|ab_nvblox_replay|qublox_node|front_cam_rgb_to_optical_tf" 2>/dev/null || true; sleep 1; pkill -KILL -f "record_ab_outputs.py|ab_nvblox_replay|qublox_node|front_cam_rgb_to_optical_tf" 2>/dev/null || true' >/dev/null 2>&1 || true
  if [[ -n "${REMOTE_PID:-}" ]]; then
    kill "${REMOTE_PID}" 2>/dev/null || true
  fi
  if [[ -n "${TARGET_HOST:-}" ]]; then
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${TARGET_HOST}" \
      "pkill -f 'qublox_node|isaac_sim_qublox_target.launch.py|front_cam_rgb_to_optical_tf' 2>/dev/null || true" \
      >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "${BACKEND}" == "nvblox" ]]; then
  PREFIX="/nvblox_node"
  echo "[ab-replay] Starting standalone nvblox_node (ROS_DOMAIN_ID=${DOMAIN_ID}, rate=${RATE}x)..."
  docker exec -e ROS_DOMAIN_ID="${DOMAIN_ID}" "${CID}" bash -c '
    source /opt/ros/jazzy/setup.bash
    source /tmp/install_baseline/setup.bash 2>/dev/null || true
    exec ros2 launch qublox_examples isaac_sim_nvblox_baseline.launch.py navigation:=False run_rviz:=False
  ' >/tmp/ab_replay_nvblox_node.log 2>&1 &
  NODE_PID=$!
  sleep 6
else
  PREFIX="/qublox_node"
  if [[ -n "${TARGET_HOST}" ]]; then
    echo "[ab-replay] Starting qublox_node on target '${TARGET_HOST}' (ROS_DOMAIN_ID=${DOMAIN_ID}, rate=${RATE}x)..."
    IP_BEFORE="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "${TARGET_HOST}" "awk '/Ip:/ {if (NR==2) print \$16}' /proc/net/snmp 2>/dev/null || echo 0")"
    ssh -tt -o BatchMode=yes -o ConnectTimeout=5 "${TARGET_HOST}" \
      "export ROS_DOMAIN_ID=${DOMAIN_ID} && \
       source /opt/ros/jazzy/setup.bash && \
       source ${REMOTE_ROOT}/install_ros2/setup.bash && \
       export FASTRTPS_DEFAULT_PROFILES_FILE=${REMOTE_ROOT}/install_ros2/qublox_examples/share/qublox_examples/config/fastdds_udp.xml && \
       ros2 launch qublox_examples isaac_sim_qublox_target.launch.py" >/tmp/ab_replay_target.log 2>&1 &
    REMOTE_PID=$!
    sleep 4
  else
    echo "[ab-replay] Starting local qublox_node (ROS_DOMAIN_ID=${DOMAIN_ID}, rate=${RATE}x)..."
    docker exec -e ROS_DOMAIN_ID="${DOMAIN_ID}" "${CID}" bash -c '
      source /opt/ros/jazzy/setup.bash
      source /tmp/install_qublox/setup.bash
      exec ros2 launch qublox_examples isaac_sim_qublox_target.launch.py
    ' >/tmp/ab_replay_local_qublox.log 2>&1 &
    NODE_PID=$!
    sleep 4
  fi
fi

echo "[ab-replay] Starting synchronized output recorder..."
docker exec -e ROS_DOMAIN_ID="${DOMAIN_ID}" "${CID}" bash -c "
  source /opt/ros/jazzy/setup.bash
  source /tmp/install_qublox/setup.bash 2>/dev/null || true
  exec python3 /tmp/record_ab_outputs.py --backend ${BACKEND} --prefix ${PREFIX} --rate ${RATE} --interval 2.0 --out /tmp/ab_replay_out
" &
REC_PID=$!
sleep 2

echo "[ab-replay] Playing golden rosbag at ${RATE}x (duration=${DURATION_S}s, 0=full)..."
if [[ "${DURATION_S}" != "0" ]]; then
  docker exec -e ROS_DOMAIN_ID="${DOMAIN_ID}" "${CID}" bash -c "
    source /opt/ros/jazzy/setup.bash
    timeout --signal=INT ${DURATION_S} ros2 bag play /tmp/ab_replay_bag --clock --rate ${RATE} || true
  "
else
  docker exec -e ROS_DOMAIN_ID="${DOMAIN_ID}" "${CID}" bash -c "
    source /opt/ros/jazzy/setup.bash
    ros2 bag play /tmp/ab_replay_bag --clock --rate ${RATE}
  "
fi

# Sample target resource stats right before shutdown
TARGET_STATS="{}"
if [[ "${BACKEND}" == "qublox" && -n "${TARGET_HOST}" ]]; then
  STAT_LINE="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "${TARGET_HOST}" "ps -C qublox_node -o %cpu=,rss= 2>/dev/null | head -n1 || echo '0 0'")"
  IP_AFTER="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "${TARGET_HOST}" "awk '/Ip:/ {if (NR==2) print \$16}' /proc/net/snmp 2>/dev/null || echo 0")"
  CPU_PCT="$(echo "${STAT_LINE}" | awk '{print $1+0}')"
  RSS_MB="$(echo "${STAT_LINE}" | awk '{printf "%.1f", ($2+0)/1024.0}')"
  IP_DIFF=$(( ${IP_AFTER:-0} - ${IP_BEFORE:-0} ))
  TARGET_STATS="{\"cpu_pct\": ${CPU_PCT}, \"rss_mb\": ${RSS_MB}, \"ip_reasm_fails\": ${IP_DIFF}}"
  echo "[ab-replay] Target stats: ${TARGET_STATS}"
fi

sleep 1
docker exec "${CID}" pkill -INT -f "record_ab_outputs.py" 2>/dev/null || true
wait "${REC_PID}" 2>/dev/null || true
REC_PID=""

rm -rf "${OUT_ABS:?}/"*
docker cp "${CID}:/tmp/ab_replay_out/." "${OUT_ABS}/"

# Inject target_stats into manifest.json
python3 - "${OUT_ABS}/manifest.json" "${TARGET_STATS}" << 'PY'
import json, sys
p, s = sys.argv[1], json.loads(sys.argv[2])
d = json.load(open(p))
d["target_stats"] = s
json.dump(d, open(p, "w"), indent=2)
PY
echo "[ab-replay] Done -> ${OUT_ABS}"
