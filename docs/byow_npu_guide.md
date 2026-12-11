# BYOW (Bring Your Own Weights) Hexagon NPU 세그멘테이션 연동 가이드

본 문서는 Arduino VENTUNO Q (`Qualcomm Dragonwing QCS8275`)의 Hexagon Tensor Processor(NPU)에서 실행하는 외부 2D 세그멘테이션 노드(QNN / ONNX Runtime)와 `qublox_ros`를 연동하는 표준 인터페이스 계약을 정의한다.

---

## 1. 아키텍처 경계 원칙

- `qublox_core`와 `ros2/` 패키지는 QNN SDK, ONNX Runtime, 사전학습 DNN 가중치(`.onnx`, `.dlc`, `.bin`)에 의존하지 않는다.
- 외부 세그멘테이션 노드가 NPU에서 생성한 **2D 바이너리/클래스 마스크(`sensor_msgs/msg/Image`)**만 `qublox_ros`의 `camera_0/mask/image` 토픽으로 전달한다.

```mermaid
flowchart LR
    Cam["RGB-D 카메라<br/>(RealSense D455 등)"] -->|"color/image_raw"| NPU["외부 NPU 세그멘테이션 노드<br/>(Hexagon HTP · QNN/ONNX)"]
    Cam -->|"depth + camera_info + TF"| Qublox["qublox_ros<br/>(Adreno A623 · Vulkan Compute)"]
    NPU -->|"/npu_segmentation/mask<br/>(mono8, 0=static, >0=dynamic)"| Qublox
    Qublox -->|"~/combined_map_slice"| Nav2["Nav2 Costmap<br/>(qublox_nav2)"]
```

---

## 2. 2D 마스크 토픽 계약

| 항목 | 규격 |
| :--- | :--- |
| 메시지 타입 | `sensor_msgs/msg/Image` |
| 인코딩 | `mono8` (또는 `8UC1`) |
| 해상도 | Depth 이미지(`camera_0/depth/image`)와 동일한 `width × height` |
| 픽셀 값 규약 | `0`: 정적 배경(Static TSDF 통합), `> 0` (`1..255`): 동적 객체(Static TSDF 오염 차단 + Dynamic Occupancy 레이어 통합 및 고속 감쇠) |
| QoS | `rclcpp::SensorDataQoS()` (`BestEffort`, `Volatile`) |

---

## 3. 실행 방법

```bash
ros2 launch qublox_examples byow_npu_segmentation.launch.py \
  depth_topic:=/camera/depth/image_rect_raw \
  camera_info_topic:=/camera/depth/camera_info \
  color_topic:=/camera/color/image_raw \
  mask_topic:=/npu_segmentation/mask \
  global_frame:=odom
```

---

## 4. 제로카피 DMA-BUF 확장 포인트 (`VK_EXT_external_memory_dma_buf`)

동일 프로세스(Composable Node) 내에서 NPU 출력 버퍼(`/dev/dma_heap/system` 기반 DMA-BUF FD)를 CPU 복사 없이 Vulkan으로 직접 전달하려면 `qublox::vk::VulkanContext::import_dmabuf_storage_buffer(int dmabuf_fd, VkDeviceSize size)`를 호출한다. Phase 0·4 실측 기준 VENTUNO Q의 Mesa Turnip 드라이버는 `VK_EXT_external_memory_dma_buf` 확장을 기본 지원한다.
