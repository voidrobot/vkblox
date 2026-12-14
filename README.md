# qublox

Qualcomm Dragonwing QCS8275(Arduino VENTUNO Q) 및 Vulkan Compute 지원 GPU 환경을 위한 실시간 3D TSDF/ESDF 복원 코어(`qublox_core`)와 ROS 2 연동 패키지(`ros2/`) 모노레포이다.

> [!NOTE]
> 본 프로젝트는 NVIDIA `nvblox`의 로보틱스 3D 매핑 아키텍처를 Vulkan Compute 기반으로 이식·재구현하는 커뮤니티 오픈소스 프로젝트이며, NVIDIA, Qualcomm 및 Arduino의 공식 프로젝트가 아니다.

---

## 1. 개요

NVIDIA의 [nvblox](https://github.com/nvidia-isaac/nvblox)는 로봇 내비게이션과 매니퓰레이션을 위한 실시간 3D TSDF/ESDF 복원, 동적 객체 분리, 2D 코스트맵 슬라이싱 기능을 제공한다. 그러나 핵심 연산 백엔드가 CUDA, `stdgpu`, `Thrust`, NVIDIA NPP(`npp*`)에 강하게 결합되어 있어 비-NVIDIA 임베디드 SoC에서 구동할 수 없다.

`qublox`는 `nvblox` 코어 라이브러리에 해당하는 핵심 자료구조와 GPU 연산 파이프라인을 **표준 C++ 및 Vulkan Compute(SPIR-V)**로 재설계하여 구현한다. 1차 타겟 플랫폼은 **Arduino VENTUNO Q**(Qualcomm Dragonwing QCS8275)이며, 표준 Vulkan 1.2+ Compute 인터페이스를 채택하여 개발용 x86_64/ARM64 호스트 GPU에서도 동일한 셰이더와 테스트 스위트를 검증할 수 있다.

---

## 2. 저장소 구조 및 모듈 경계

`qublox`는 **순수 C++20 / Vulkan Compute 코어(`qublox_core/`)**와 **ROS 2 래퍼 패키지(`ros2/`)**를 계층 분리한 모노레포로 구성한다. `qublox_core/`는 ROS 2 및 NPU 추론 런타임에 의존하지 않는 순수 CMake 패키지로 유지하며, `<build_type>cmake</build_type>` 최소 `package.xml`을 통해 단독 CMake 빌드와 `colcon` 빌드를 모두 지원한다.

| 구분 | 위치 / 포함 여부 | 설명 |
| :--- | :---: | :--- |
| 3D 맵 레이어 (`TSDF`, `ESDF`, `Color`, `Occupancy`, `Freespace`, `Mesh`) | `qublox_core/` | $8 \times 8 \times 8$ 희소 `VoxelBlock` 기반 볼류메트릭 맵 관리 |
| Vulkan Compute 연산 백엔드 | `qublox_core/` | 블록 해시맵, 프러스텀 할당, TSDF/Color 통합, 병렬 ESDF, Marching Cubes |
| CPU 레퍼런스 백엔드 | `qublox_core/` | 수치 정합성 검증용 결정론적 골든 오라클 |
| 외부 마스크 및 센서 입력 C++ API | `qublox_core/` | Depth/Color 이미지, 3D LiDAR 포인트클라우드, Pose, 2D Segmentation Mask 버퍼 입력 |
| ROS 2 래퍼 (`qublox_msgs`, `qublox_ros_common`, `qublox_ros`, `qublox_nav2`, `qublox_rviz_plugin`, `qublox_examples`) | `ros2/` | `find_package(qublox_core REQUIRED)`로 코어를 소비하는 ROS 2 / Nav2 / RViz2 연동 계층 |
| NPU 추론 런타임(QNN/ONNX) 및 사전학습 가중치 | 제외 | 외부 추론 노드가 생성한 2D 마스크 버퍼만 입력받는 BYOW(Bring Your Own Weights) 계약 적용 |

---

## 3. 타겟 하드웨어 및 시스템 역할 분담

### 1차 타겟: Arduino VENTUNO Q (MPU 측)

공식 매뉴얼 기준 Arduino VENTUNO Q의 MPU(Qualcomm Dragonwing QCS8275) 사양은 다음과 같다.

- **CPU**: Octa-core Kryo Gen 6 (최대 2.35 GHz)
- **GPU**: Qualcomm Adreno A623 (877 MHz)
- **NPU**: Qualcomm Hexagon Tensor Processor (최대 40 dense TOPS)
- **메모리**: 16 GB LPDDR5 (`2x8GB`) 통합 메모리
- **OS**: 업스트림 지원 Ubuntu Linux (보조 MCU인 STM32H5F5는 Zephyr OS 구동)

### 워크스페이스 전체 파이프라인에서의 `qublox` 위치

```mermaid
flowchart LR
    Sensor["센서 입력<br/>Depth / Color / LiDAR / Pose"] --> Core["qublox 코어<br/>Adreno A623 · Vulkan Compute<br/>TSDF · ESDF · Mesh · 2D Slice"]
    NPU["외부 세그멘테이션 노드<br/>Hexagon NPU · QNN/ONNX"] -->|"2D Mask 버퍼 (BYOW)"| Core
    Core -->|"2D ESDF 슬라이스 / 3D Mesh"| Downstream["외부 소비 계층<br/>ROS 2 · Nav2 · RViz"]
```

---

## 4. 핵심 기술 설계

### 4.1. Vulkan Compute 단일 GPU 백엔드

- **셰이더 스택**: GLSL(또는 Slang)로 작성한 컴퓨트 셰이더를 빌드 시점에 SPIR-V로 컴파일한다. OpenCL과 이중 관리하지 않고 Vulkan Compute에 집중한다.
- **통합 메모리(UMA) 최적화**: LPDDR5 통합 메모리 환경에서 불필요한 호스트-디바이스 복사를 제거하기 위해 `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT` 메모리 힙을 우선 활용한다.
- **제로카피 확장 훅**: 향후 외부 카메라/NPU 파이프라인과의 제로카피 연동을 위해 `VK_EXT_external_memory_dma_buf` 임포트 인터페이스를 확장 포인트로 설계한다.

### 4.2. CUDA 전용 의존성 대체 전략

| 원본 `nvblox` 의존성 | `qublox` 대체 설계 |
| :--- | :--- |
| CUDA Runtime / `.cu` 커널 | Vulkan 1.2+ Compute Pipeline, Command Buffer, Timeline Semaphore |
| `stdgpu` GPU 해시맵 + raw 포인터(`VoxelBlock*`) | 고정 크기 블록 풀(Slab) + `uint32_t` 슬롯 인덱스 기반 Open-Addressing 해시 테이블 (`atomicCompSwap`) |
| `Thrust` (scan, compact, sort, unique) | Vulkan Compute 전용 병렬 Prefix-Sum(Blelloch/Decoupled Lookback) 및 Stream Compaction 커널 |
| NVIDIA NPP (`npp*` 이미지 전처리/마스킹) | 경량 Vulkan Compute 2D 이미지 커널 (리사이즈, 침식/팽창, 마스크 적용) |
| CUDA `UnifiedMemory` | Vulkan UMA 메모리 할당자(VMA 활용 검토) + 명시적 메모리 배리어 |

### 4.3. 부동소수점 원자적 연산 및 이식성 전략

- Adreno 드라이버 환경에서 32비트 부동소수점 원자적 연산(`VK_EXT_shader_atomic_float`) 미지원 가능성에 대비한다.
- TSDF 가중 평균 갱신은 **복셀 단위 스레드 매핑(Gather 방식)**으로 설계하여 원자적 연산 충돌 자체를 원천 회피한다.
- 불가피한 부동소수점 원자적 갱신 구간은 `atomicCompSwap` 기반 CAS(Compare-And-Swap) 루프 폴백을 제공한다.

### 4.4. 수치 정합성 검증 원칙

- CPU 레퍼런스 백엔드는 성능 최적화(ARM NEON 튜닝) 대상이 아니라 **GPU 커널의 정확도를 검증하는 결정론적 오라클**로 유지한다.
- 모든 핵심 연산(TSDF 통합, ESDF 스윕, 2D 슬라이스, Marching Cubes)은 동일 입력에 대해 CPU 레퍼런스 대비 허용 오차 내 일치 여부를 자동 테스트로 검증한다.

---

## 5. 빌드 및 실행 가이드 (`v0.1.0`)

### 5.1. `qublox_core` 단독 빌드 (ROS 2 비의존, 순수 CMake)

```bash
cmake -S qublox_core -B build/qublox_core -DCMAKE_BUILD_TYPE=Release
cmake --build build/qublox_core -j$(nproc)
ctest --test-dir build/qublox_core --output-on-failure

# 타겟 GPU 역량 및 대역폭 벤치마크
./build/qublox_core/qublox_phase0_bench

# 종단간 실시간 프로파일 및 연속 소크 테스트
./build/qublox_core/qublox_e2e_bench --soak-sec 60
```

### 5.2. ROS 2 워크스페이스 통합 빌드 (`colcon`)

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths . --cmake-args -DCMAKE_BUILD_TYPE=Release
# Nav2 미설치 타겟 보드의 경우:
# colcon build --base-paths . --packages-skip qublox_nav2 --cmake-args -DCMAKE_BUILD_TYPE=Release
```

### 5.3. Docker 기반 개발·테스트·시뮬레이션 환경

호스트에 네이티브 ROS 2를 설치하지 않고 빌드·단위 테스트·RViz2/Nav2 연동·원본 `isaac_ros_nvblox` 대조 및 Isaac Sim 6.2.0 시뮬레이션을 재현하려면 [`docker/README.md`](docker/README.md)의 표준 Docker 구성을 사용한다.

```bash
docker compose -f docker/compose.yaml build dev
docker compose -f docker/compose.yaml run --rm dev
```

### 5.4. Arduino VENTUNO Q (`Adreno A623`) 실측 성능 요약

| 항목 | 실측치 (`640×480`, `5 cm` 복셀, `1,988` 블록) |
| :--- | :---: |
| TSDF Depth 통합 (매 프레임) | Wall `3.59 ms` / GPU `0.98 ms` |
| Color 통합 (매 프레임) | Wall `1.68 ms` / GPU `0.46 ms` |
| 2D ESDF 슬라이스 (정적+동적 결합, 매 3프레임) | Wall `4.43 ms` / GPU `2.27 ms` |
| 증분 Marching Cubes 메시 (dirty 블록, 매 10프레임) | Wall `14.64 ms` / GPU `5.19 ms` |
| 결합 파이프라인 실효 처리량 | **`15.38 ms` (`65.02 FPS`)** |
| 60초 연속 소크 (`3,342` 프레임, 풀 메시 기준) | `55.69 FPS`, `VmRSS = 175.49 MiB` (변동 `0.00 MiB`), GPU `36.2 °C` |

상세 단계별 리포트는 `docs/` 디렉터리(`phase0_vulkan_report.md` ~ `phase6_v0_1_0_release_report.md`, `byow_npu_guide.md`)를 참조한다.

---

## 6. 라이선스 및 저작권 원칙

- **라이선스**: 원본 `nvblox`와 동일한 **Apache License 2.0**([LICENSE](LICENSE))을 채택한다.
- **저작권 및 출처 고지**: 상세한 원본 저작권 및 제3자 고지 사항은 [NOTICE](NOTICE)를 참조한다.
  1. `nvblox` / `isaac_ros_nvblox` (NVIDIA CORPORATION, Apache-2.0), `voxblox` (ETHZ ASL, BSD-3-Clause) 및 Marching Cubes 테이블 원저작자(MIT)의 저작권 고지와 변경 내역을 [NOTICE](NOTICE) 및 파생 파일 헤더에 보존한다.
  2. 사전학습 DNN 가중치 바이너리(`.onnx`, `.dlc`, `.bin` 등)는 본 저장소에 포함하지 않는다.
