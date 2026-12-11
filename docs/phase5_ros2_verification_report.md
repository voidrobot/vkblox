# Phase 5: ROS 2 래퍼 패키지 구현 및 `quickstart` `rosbag` 종단간 검증 리포트

본 문서는 `ROADMAP.md` Phase 5의 완료 산출물로서, `reference/isaac_ros_nvblox` (`v5.1-0`) 대조 기반 `ros2/` 6개 패키지 구현 결과, `colcon build` 의존성 체인 검증 및 NVIDIA `quickstart` `rosbag` 종단간 재생 결과를 기록한다.

---

## 1. 구현 패키지 목록 (`qublox/ros2/`)

| 패키지 | 역할 | 핵심 인터페이스 (원본 `isaac_ros_nvblox` 정렬) |
| :--- | :--- | :--- |
| `qublox_msgs` | 커스텀 메시지·서비스 | `DistanceMapSlice.msg`, `Mesh.msg`, `MeshBlock.msg`, `Index3D.msg`, `FilePath.srv` |
| `qublox_ros_common` | ROS ↔ `qublox_core` 변환 | `32FC1`/`16UC1` Depth, `rgb8`/`bgr8`/`rgba8` Color, `mono8` Mask, `CameraInfo`, TF, `DistanceMapSlice`, `Mesh`, `Marker` |
| `qublox_ros` | Composable Node + 단독 노드 | `QubloxNode` (`camera_0/depth`, `color`, `mask` 구독; `~/static_map_slice`, `~/combined_map_slice`, `~/mesh`, `~/mesh_marker` 발행; `~/save_ply` 서비스) |
| `qublox_nav2` | Nav2 2D ESDF 코스트맵 플러그인 | `qublox::nav2::QubloxCostmapLayer` (`nav2_costmap_2d::Layer` pluginlib 등록) |
| `qublox_rviz_plugin` | RViz2 3D 메시 시각화 플러그인 | `qublox::rviz::QubloxMeshDisplay` (`rviz_common::Display` pluginlib 등록) |
| `qublox_examples` | Launch·YAML·BYOW NPU 예제 | `quickstart_rosbag.launch.py`, `byow_npu_segmentation.launch.py`, `qublox_default.yaml`, `docs/byow_npu_guide.md` |

---

## 2. `colcon build` 검증 결과

| 환경 | 빌드 대상 | 결과 | 소요 시간 |
| :--- | :--- | :---: | :---: |
| 호스트 Docker (`ros2_isaac_ros_dev:jazzy`, `x86_64`) | 전체 7개 패키지 (`qublox_core` + `ros2/*` 6개) | **PASS** (7/7) | `19.5 s` |
| 타겟 보드 (`ventuno-q`, `ARM64` Ubuntu 24.04 Jazzy) | 6개 패키지 (`qublox_nav2` 제외 — `nav2_costmap_2d` 미설치) | **PASS** (6/6) | `1m 34s` |

---

## 3. NVIDIA `quickstart` `rosbag` 종단간 재생 검증

- **입력**: `dataset/isaac_ros_nvblox_quickstart/isaac_ros_nvblox/quickstart` (`7.8 s`, `960×600` `32FC1` Depth 166프레임 + Left RGB 166프레임 + `/tf` 501건, `global_frame = odom`).
- **실행**: `ros2 launch qublox_examples quickstart_rosbag.launch.py global_frame:=odom` + `ros2 bag play --rate 1.0`.
- **결과**:
  - `/qublox_node/static_map_slice`: **`39`회 발행**, `320 × 312` (`0.05 m` 해상도), 관측 셀 **`20,235`개**, 거리 **`0.0 m ~ 2.0 m`**
  - `/qublox_node/mesh`: **`14`회 발행**, **`98,893`개 삼각형** (`310,032` 버텍스)
  - `/qublox_node/mesh_marker`: **`13`회 발행**
  - `/qublox_node/save_ply` 서비스: **`success = True`**, `21 MiB` 표준 ASCII PLY 메시 파일 정상 저장
