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
  rviz2 -d /workspace/qublox/ros2/qublox_examples/rviz/isaac_sim_warehouse.rviz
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

### 3.1. 이미지 빌드 및 Pull (최초 1회)

```bash
docker compose -f docker/compose.yaml --profile isaac-ros build isaac-ros
docker compose -f docker/compose.yaml --profile sim pull isaac-sim
```

### 3.2. 2-Stage 시뮬레이션 실행 워크플로우 (권장)

시뮬레이션은 **Stage 1(환경·컨테이너 1회 기동)**과 **Stage 2(환경 리셋 + ROS 서비스 반복 재실행)**의 2단계로 운용한다. 매 테스트마다 Isaac Sim 6.2.0 컨테이너를 재시작하지 않고 두 컨테이너(`isaac-sim`, `isaac-ros`)를 상주 유지한 채 ROS 서비스(`ros2 launch`)만 교체·재실행한다.

#### Stage 1 — 최초 1회: 컨테이너 및 Isaac Sim 환경 상주 기동

```bash
# 상주 컨테이너(isaac-sim + isaac-ros) 기동 및 Nova Carter Warehouse(+ 보행자) 로드
export DISPLAY=:0   # 호스트 활성 DISPLAY 번호 확인: ls /tmp/.X11-unix/
./docker/demo.sh up

# (선택) Isaac Sim 씬 로딩 완료 로그 확인
docker compose -f docker/compose.yaml --profile sim logs -f isaac-sim

# 최초 ROS 서비스 실행 (아래 중 하나 선택)
./docker/demo.sh baseline                       # 원본 NVIDIA isaac_ros_nvblox + Nav2 + RViz2
./docker/demo.sh qublox --target <ssh-host>     # 타겟 보드 qublox_node + 호스트 Nav2/RViz2
./docker/demo.sh qublox --local                 # 호스트 단독 qublox + Nav2/RViz2
```

#### Stage 2 — 반복 실행: 시뮬레이션 환경만 리셋하고 ROS 서비스 재실행

새 테스트를 시작할 때 컨테이너를 내리지 않는다. 기존 ROS 서비스만 종료하고 Isaac Sim의 로봇·보행자·`/clock`을 초기 상태(`t=0`)로 리셋한 뒤, 원하는 ROS 서비스만 다시 실행한다.

```bash
# 원스톱 실행 (--reset: stop-ros -> reset-sim -> ros2 launch 자동 수행, 빌드 캐시 재사용)
./docker/demo.sh baseline --reset
./docker/demo.sh qublox --target <ssh-host> --reset
./docker/demo.sh qublox --local --reset --rebuild   # 코드 수정 후 재빌드가 필요할 때 --rebuild 추가

# 단계별 수동 제어가 필요할 때:
./docker/demo.sh stop-ros            # 컨테이너 유지, 내부 ROS launch/RViz2만 종료 (--target <ssh-host> 지정 시 타겟도 종료)
./docker/demo.sh reset-sim           # Isaac Sim 재시작 없이 SIGUSR1(stop -> play)로 로봇·보행자·/clock 초기화
./docker/demo.sh baseline            # ROS 서비스만 재실행
```

### 3.3. 실행 중인 컨테이너 접속 및 전체 종료

```bash
# 실행 중인 상주 컨테이너에 대화형 bash 접속 (기본값: isaac-ros, 선택: dev | isaac-sim)
./docker/demo.sh shell
./docker/demo.sh shell isaac-sim

# 모든 데모 컨테이너 종료 및 제거
./docker/demo.sh down
```

- `isaac-sim`, `isaac-ros`, `dev` 컨테이너는 모두 `network_mode: host`와 기본 프로파일 `ros2/qublox_examples/config/fastdds_udp.xml`을 공유하므로, 컨테이너 재시작 없이 호스트 내부 컨테이너 간 통신과 LAN 타겟 보드(`qublox_node`) 통신을 모두 수행한다.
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
