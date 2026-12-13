# `qublox` 표준 Docker 개발·테스트·시뮬레이션 환경

호스트 OS에 네이티브 ROS 2를 설치하지 않고도 `qublox`의 빌드, Vulkan Compute 검증, Nav2/RViz2 시각화, `rosbag` 재생, 그리고 원본 `isaac_ros_nvblox` 및 Isaac Sim 6.2.0 연동 대조 테스트를 재현하고 완료 후 깔끔하게 소각할 수 있는 표준 Docker 구성이다.

## 1. 서비스 구성

| 서비스 | 이미지 | 프로필 | 용도 및 전제 조건 |
| :--- | :--- | :--- | :--- |
| `dev` | `qublox-dev:jazzy` (`osrf/ros:jazzy-desktop` 기반) | 기본 | `qublox_core` + `ros2/*` 빌드/단위 테스트, Vulkan Validation Layer(`llvmpipe`/GPU), Nav2(`qublox_nav2`), RViz2, `rosbag` 재생·변환. **NVIDIA GPU·Isaac ROS 불필요** |
| `isaac-ros` | `qublox-isaac-ros:jazzy` (Isaac ROS `release-4.6`, ROS 2 Jazzy 최신) | `isaac-ros` | 원본 `isaac_ros_nvblox` 및 Carter Nav2 튜토리얼 A/B 대조 검증. NVIDIA GPU + Linux 드라이버 `595+` + `nvidia-container-toolkit` 필요 |
| `isaac-sim` | `nvcr.io/nvidia/isaac-sim:6.2.0` | `sim` | Nova Carter Warehouse(+ 보행자) 3D 시뮬레이션 및 ROS 2 Jazzy Bridge. NVIDIA RTX GPU + Linux 드라이버 `595.58.03+` 필요 |

---

## 2. 빠른 시작 (`dev` — 순수 ROS 2 Jazzy + Vulkan)

아래 명령은 `qublox/` 저장소 루트에서 실행한다.

### 2.1. 이미지 빌드

```bash
docker compose -f docker/compose.yaml build dev
```

### 2.2. `qublox_core` + `ros2/*` 통합 빌드 및 단위 테스트

```bash
docker compose -f docker/compose.yaml run --rm dev bash -c "
  source /opt/ros/jazzy/setup.bash &&
  colcon --log-base /tmp/log_colcon build --base-paths /workspace/qublox \
    --build-base /tmp/build_colcon --install-base /tmp/install_colcon \
    --cmake-args -DCMAKE_BUILD_TYPE=Release &&
  VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    ctest --test-dir /tmp/build_colcon/qublox_core --output-on-failure &&
  colcon --log-base /tmp/log_colcon test --base-paths /workspace/qublox \
    --build-base /tmp/build_colcon --install-base /tmp/install_colcon \
    --packages-select qublox_ros_common qublox_nav2 --event-handlers console_direct+
"
```

### 2.3. RViz2 시각화 및 `rosbag` 재생 (타겟 보드 연동)

```bash
# X11 접근 허용 (호스트 활성 DISPLAY 확인: ls /tmp/.X11-unix/)
export DISPLAY=:0
xhost +local:docker

# RViz2 실행
docker compose -f docker/compose.yaml run --rm dev bash -c "
  source /opt/ros/jazzy/setup.bash &&
  rviz2 -d /workspace/qublox/ros2/qublox_examples/rviz/quickstart.rviz
"

# 외부 데이터셋 디렉터리를 마운트하여 rosbag 재생
docker compose -f docker/compose.yaml run --rm \
  -v /path/to/dataset:/dataset:ro \
  dev bash -c "
  source /opt/ros/jazzy/setup.bash &&
  ros2 bag play /dataset/isaac_ros_nvblox_quickstart/isaac_ros_nvblox/quickstart --rate 0.5
"
```

---

## 3. 원본 `isaac_ros_nvblox` 대조 및 Isaac Sim 6.2.0 연동 (선택)

NVIDIA RTX GPU(Linux 드라이버 `595.58.03+`)와 `nvidia-container-toolkit`이 설치된 호스트에서 사용한다.

```bash
# 1) Isaac ROS 4.6 (ROS 2 Jazzy) 대조 이미지 빌드 및 Isaac Sim 6.2.0 Pull
docker compose -f docker/compose.yaml --profile isaac-ros build isaac-ros
docker compose -f docker/compose.yaml --profile sim pull isaac-sim

# 2) 터미널 1: Isaac Sim 6.2.0 기동 (Nova Carter Warehouse + 보행자 자동 로드·재생)
export DISPLAY=:0   # 호스트 활성 DISPLAY 번호 확인: ls /tmp/.X11-unix/
./docker/demo.sh sim

# 3A) 터미널 2 (Baseline): 원본 NVIDIA isaac_ros_nvblox + Nav2 + RViz2 실행
./docker/demo.sh baseline

# 3B) 터미널 2 (qublox 타겟 보드 연동): 타겟 보드 qublox_node 자동 기동 + 호스트 Nav2/RViz2 실행
# (사전에 타겟 보드에 최신 qublox/를 동기화·빌드해 두어야 한다)
./docker/demo.sh qublox --target <ssh-host>

# 3C) 터미널 2 (qublox 호스트 단독 시험, 타겟 보드 없이)
./docker/demo.sh qublox --local

# 종료 및 컨테이너 정리
./docker/demo.sh down
```

- `isaac-sim`, `isaac-ros`, `dev` 컨테이너는 모두 `network_mode: host`와 `ros2/qublox_examples/config/fastdds_udp.xml`을 공유하므로, 호스트 내부 컨테이너 간 및 LAN으로 연결된 타겟 보드(`qublox_node`)와 동일한 `ROS_DOMAIN_ID`(기본값 `0`)로 즉시 통신한다.
- Baseline과 `qublox` 런치 파일은 [ros2/qublox_examples/launch/](../ros2/qublox_examples/launch/)에 쌍으로 배치되어 있다:
  - `isaac_sim_nvblox_baseline.launch.py`: 원본 `nvblox_examples_bringup` 기준선 (`mode:=people_segmentation`, `num_cameras:=1`, `navigation:=True`)
  - `isaac_sim_qublox_target.launch.py`: 타겟 보드(또는 로컬) `qublox_node` (`mapping_type:=dynamic`, 사람 마스크 입력 포함)
  - `isaac_sim_qublox_host.launch.py`: 호스트 Nav2(`qublox::nav2::QubloxCostmapLayer`) + `semantic_label_conversion` + RViz2

---

## 4. 테스트 완료 후 환경 완전 소각 (Teardown & Purge)

개발·테스트가 끝난 뒤 관련 컨테이너, 이미지, 빌드 캐시를 호스트에서 완전히 제거하려면 아래 명령을 실행한다.

```bash
# 1) 실행 중인 컨테이너 및 캐시 볼륨 정리
docker compose -f docker/compose.yaml --profile isaac-ros --profile sim down -v --remove-orphans

# 2) 본 환경 이미지 소각
docker rmi qublox-dev:jazzy qublox-isaac-ros:jazzy nvcr.io/nvidia/isaac-sim:6.2.0 2>/dev/null || true

# 3) 댕글링 이미지 및 빌드 캐시 정리
docker image prune -f
docker builder prune -af
```
