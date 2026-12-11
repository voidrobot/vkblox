# 프로젝트 기획서: `qublox`

**Qualcomm SoC(Adreno GPU / Hexagon NPU) 기반 실시간 3D TSDF/ESDF 복원 및 로보틱스 내비게이션 매핑 엔진**

---

## 1. 배경 및 목적 (Background & Objective)

* **문제 정의:** NVIDIA의 [nvblox](https://github.com/nvidia-isaac/nvblox)([Isaac ROS Nvblox](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox))는 실시간 3D TSDF/ESDF 복원, 동적 객체/사람 분리, 2D 코스트맵 슬라이싱([Nav2](https://github.com/ros-navigation/navigation2) 연동) 등 모바일 로봇 및 매니퓰레이션 주행에 최적화된 기능 구성을 갖추고 있다. 그러나 핵심 연산 백엔드가 NVIDIA CUDA 및 `stdgpu` 등 전용 라이브러리에 강하게 결합되어 있어 Qualcomm Robotics 플랫폼(QCS/RB 시리즈, QIRP 환경 등)에서 직접 구동할 수 없다.
* **기존 대안의 한계:**
* **Voxblox:** CPU 기반의 계보상 원형이나 ROS 1 중심의 레거시 구조로 최신 ROS 2 및 실시간 동적 환경 파이프라인으로 쓰기에 노후화되어 있다.
* **[Wavemap](https://github.com/ethz-asl/wavemap):** 다중 해상도 웨이블릿 기반 3D 점유(Occupancy) 맵 표현에는 탁월하나, 내비게이션 플래너용 연속 거리 필드(ESDF) 및 동적 객체 분리 런타임 파이프라인과는 목적이 다르다.


* **프로젝트 목표:** Apache 2.0 라이선스로 공개된 [nvblox](https://github.com/nvidia-isaac/nvblox) C++ 코어의 **로봇 특화 아키텍처와 기능적 쓰임새를 계승**하되, 연산 백엔드를 Qualcomm 이종 컴퓨팅(Heterogeneous Computing) 아키텍처에 맞게 재설계하여 오픈소스 라이브러리 `qublox`로 구현·공개한다.

---

## 2. 타겟 하드웨어 및 연산 분담 아키텍처

Qualcomm SoC 내부의 각 가속기 특성에 맞춰 파이프라인을 기능 단위로 분리 배치한다.

| 파이프라인 단계 | 타겟 연산 유닛 | 구현 전략 및 기술 스택 | 비고 |
| --- | --- | --- | --- |
| **1. 사람/동적 객체 세그멘테이션** | **Hexagon NPU (HTP)** | QNN (Qualcomm AI Engine Direct) / ONNX Runtime QNN EP | 정적 텐서 추론에 최적화된 NPU에 오프로드 |
| **2. 스테레오 Depth / VSLAM** | **Hexagon NPU + DSP/GPU** | Qualcomm QIRP / RB SDK 기반 센서 파이프라인 | 제로카피(DMA-BUF) 메모리 연동 지향 |
| **3. 3D TSDF / ESDF / Meshing** | **Adreno GPU** (1순위) 또는 **Kryo CPU** (경량 옵션) | **OpenCL 3.0 / Vulkan Compute** 커널 포팅 (보조: ARM NEON SIMD) | 동적 복셀 블록 해싱 및 병렬 스윕 연산 수행 |
| **4. 2D 코스트맵 슬라이싱 & ROS 2 연동** | **Kryo CPU** | C++ 코어 상위 레이어 + ROS 2 (`nav2_costmap_2d`, `rviz2`) | 기존 `nvblox` C++ 인터페이스 구조 재사용 |

---

## 3. 핵심 기술 구현 방안 (Technical Design)

### 3.1. 코어 연산 백엔드 포팅 전략 (`nvblox` CUDA → Adreno GPGPU)

1. **실행 모델 전환 (SIMT 매핑):**
* CUDA의 Grid / Block / Warp 및 Shared Memory 기반 병렬 커널(`.cu`)을 Adreno GPU에 친화적인 **OpenCL 또는 Vulkan Compute 셰이더**로 1:1 재작성한다.
* 메모리 전송 병목을 줄이기 위해 CPU-GPU 간 통합 메모리(Unified Memory / ION / DMA-BUF) 매핑을 적극 활용한다.


2. **동적 복셀 블록 해시맵 대체:**
* CUDA 전용 `stdgpu` 기반 해시 테이블(`VoxelBlock` $8 \times 8 \times 8$ 관리)을 걷어내고, OpenCL/Vulkan 원자적 연산(`atomic_cmpxchg`, `atomic_min`) 기반의 오픈 어드레싱(Open-Addressing) GPU 해시 테이블을 자체 구현한다.


3. **병렬 3D ESDF 전파 및 메시 추출:**
* `nvblox`의 블록 단위 병렬 3D 스윕(Block-wise ESDF Sweep) 알고리즘과 마칭 큐브(Marching Cubes) 로직을 연산 백엔드 추상화 계층(HAL: Hardware Abstraction Layer) 아래로 캡슐화한다.


4. **로컬 슬라이딩 윈도우 경량 모드 (CPU Fallback / Hybrid):**
* 저전력 모드나 GPU 점유율이 높은 환경을 위해, 로컬 반경(예: 5~10m) 및 5cm 복셀 해상도로 제한된 **ARM NEON 멀티스레드 백엔드**를 선택적 컴파일 옵션으로 제공한다.



### 3.2. BYOW(Bring Your Own Weights) 기반 동적 객체 분리 설계

* **가중치 분리 아키텍처:** 독점 라이선스 이슈가 있는 NVIDIA 사전학습 모델(`PeopleSemSegNet` 등)을 배제하고, `qublox` 코어는 외부에서 생성된 **2D Segmentation Mask 버퍼**를 입력받는 표준 C++ API만 제공한다.
* **NPU 추론 플러그인 구조:** 사용자가 Qualcomm AI Hub 또는 QNN으로 양자화한 경량 세그멘테이션 모델(예: YOLOv8-seg, DDRNet, DeepLabV3+)을 별도 노드에서 실행하고, 마스크 토픽/공유 버퍼만 `qublox`에 연결하도록 구성한다.

### 3.3. 센서 및 ROS 2 인터페이스 호환성

* **입력 추상화:** Depth 이미지, Color 이미지, 3D LiDAR 포인트클라우드, 4×4 Camera Pose 행렬을 입력받는 `nvblox`의 센서 인터페이스를 유지한다.
* **ROS 2 패키지 구성:**
* `qublox_core`: 미들웨어 독립적인 순수 C++ / GPGPU 코어 라이브러리
* `qublox_ros`: ROS 2 노드 래퍼 및 센서/마스크 구독기
* `qublox_nav2`: [Nav2](https://github.com/ros-navigation/navigation2) 연동을 위한 2D ESDF 코스트맵 플러그인
* `qublox_rviz_plugin`: 3D 메시 및 복셀 실시간 시각화 플러그인



---

## 4. 라이선스 및 오픈소스 거버넌스 계획

* **라이선스 채택:** 원본 [nvblox](https://github.com/nvidia-isaac/nvblox)와 동일한 **Apache License 2.0**을 채택하여 상업적·학술적 활용 및 재배포 자유도를 보장한다.
* **법적·상표권 준수 체크리스트:**
1. 원본 `LICENSE`, `NOTICE` 파일 및 NVIDIA/ETH 저작권 헤더를 보존하고, 수정·신규 작성된 파일에 변경 내역 주석을 명시한다.
2. 어떠한 사전학습 DNN 가중치 바이너리(`.onnx`, `.dlc`, `.bin` 등)도 저장소에 직접 포함하지 않는다.
3. 저장소 명칭(`qublox`) 및 문서 상단에 *"Qualcomm SoC 환경을 위한 nvblox 기반 커뮤니티 오픈소스 포트이며, Qualcomm 및 NVIDIA의 공식 프로젝트가 아님"*을 명확히 고지한다.



---

## 5. 단계별 개발 로드맵 (Milestones)

* **Phase 1 — 코어 추상화 및 CPU 레퍼런스 검증:**
* `nvblox` C++ 코드베이스에서 CUDA 의존부(`stdgpu`, `.cu` 커널, 스트림 메모리 풀) 분리 및 백엔드 HAL 인터페이스 정의
* 단일 스레드/ARM NEON 기반 최소 동작 프로토타입(TSDF 누적 → 2D ESDF 슬라이싱) 구축 및 Replica/Redwood 데이터셋 정합성 검증


* **Phase 2 — Adreno GPU (OpenCL / Vulkan Compute) 백엔드 구현:**
* GPU 복셀 블록 해시맵, TSDF 퓨전, 병렬 ESDF 스윕, 마칭 큐브 커널 포팅
* Qualcomm 타겟 보드에서 5cm 복셀 기준 실시간성(30Hz 입력 대응) 벤치마크 및 메모리 프로파일링


* **Phase 3 — Hexagon NPU 동적 객체 분리 및 QIRP 통합:**
* 2D 세그멘테이션 마스크 입력 인터페이스 및 Dynamic/Freespace 레이어 활성화
* QNN 기반 경량 세그멘테이션 예제 파이프라인 및 DMA-BUF 제로카피 연동 구현


* **Phase 4 — ROS 2 / Nav2 패키지 완성 및 공개:**
* `qublox_nav2` 코스트맵 플러그인 및 RViz 시각화 플러그인 연동
* Docker 빌드 환경, 벤치마크 리포트, BYOW 가이드를 포함한 GitHub 초기 릴리즈(`v0.1.0`) 공개