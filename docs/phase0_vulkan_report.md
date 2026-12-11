# Phase 0: Arduino VENTUNO Q Vulkan 역량 실측 리포트

본 문서는 `ROADMAP.md` Phase 0의 완료 산출물로서, Arduino VENTUNO Q (`Qualcomm Dragonwing QCS8275`, `Adreno A623`) 실기에서 직접 측정한 Vulkan 드라이버 역량, 컴퓨트 제한, 메모리 힙 구조, 마이크로벌치마크 수치 및 후속 Phase(1~4)에 적용할 확정 설계 제약을 기록한다.

---

## 1. 측정 환경

| 항목 | 타겟 보드 (`ventuno-q`, ARM64) | 호스트 검증 환경 (`x86_64`, Docker) |
| :--- | :--- | :--- |
| OS / 커널 | Ubuntu 24.04.5 LTS / `6.8.0-1090-qcom` (`aarch64`) | Ubuntu 24.04 (`ros2_isaac_ros_dev:jazzy` 컨테이너) |
| 컴파일러 / 빌드 | `g++ 13.3.0`, `cmake 3.28.3` | `g++ 13.3.0`, `cmake` |
| SPIR-V 컴파일러 | `glslangValidator 15.1.0` (`glslc` 미설치) | `glslc` (`glslangValidator` 미설치) |
| Vulkan Loader / 헤더 | `libvulkan-dev 1.3.275.0-1build1` | `libvulkan-dev 1.3.275` |
| 활성 Vulkan 디바이스 | `Adreno623` (`INTEGRATED_GPU`), `turnip Mesa 25.2.8` | `llvmpipe` (`CPU`), `Mesa 25.2.8` (LLVM 20.1.2) |
| 보조 디바이스 | `llvmpipe` (`CPU`), `Mesa 25.2.8` | - |
| Validation Layer | 미설치 (`VK_LAYER_KHRONOS_validation` 부재) | 미설치 (호스트 네이티브·컨테이너 모두 별도 설치 필요) |

---

## 2. Arduino VENTUNO Q (`Adreno623` / Mesa Turnip) Vulkan 역량 실측

`qublox_phase0_bench`로 타겟 실기에서 직접 조회한 `VkPhysicalDevice` 속성이다.

### 2.1 디바이스 및 컴퓨트 제한

| 항목 | 실측값 |
| :--- | :--- |
| 디바이스명 / 타입 | `Adreno623` (`INTEGRATED_GPU`) |
| Vendor ID / Device ID | `0x5143` / `0x6020300` |
| 드라이버 | `turnip Mesa driver \| Mesa 25.2.8-0ubuntu0.24.04.5` |
| Vulkan API 버전 | `1.3.318` (ICD 선언 `1.4.318`) |
| 컴퓨트 큐 패밀리 | `family=0`, `count=1`, `timestampValidBits=48`, `timestampPeriodNs=52.0833` |
| `maxComputeSharedMemorySize` | `32,768 B` (`32 KiB`) |
| `maxComputeWorkGroupInvocations` | `2,048` |
| `maxComputeWorkGroupSize` | `[1024, 1024, 1024]` |
| `maxStorageBufferRange` | **`128 MiB`** |
| `subgroupSize` | **`128`** (`COMPUTE` 스테이지 지원) |
| Subgroup 연산 | `BASIC`, `VOTE`, `ARITHMETIC`, `BALLOT`, `SHUFFLE`, `SHUFFLE_REL`, `CLUSTERED` |

### 2.2 메모리 힙 및 UMA 구조

| 힙 / 메모리 타입 | 크기 / 플래그 |
| :--- | :--- |
| `heap[0]` | `11,463 MiB` (`DEVICE_LOCAL`, 약 11.2 GiB) |
| `type[0]` (`heap=0`) | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` |
| `type[1]` (`heap=0`) | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED` |
| `type[2]` (`heap=0`) | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_CACHED` |

단일 통합 메모리(UMA) 힙으로 구성되며, CPU와 GPU가 별도 스테이징 복사 없이 동일 `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` 버퍼를 직접 공유한다.

### 2.3 핵심 확장 및 Vulkan 1.2 기능 지원 여부

| 확장 / 기능 | 지원 여부 | 비고 |
| :--- | :---: | :--- |
| `VK_EXT_external_memory_dma_buf` | **YES** | Phase 4 제로카피 외부 버퍼 임포트 훅 활성화 가능 |
| `VK_EXT_shader_atomic_float` | **NO** | `atomicAdd(float)` 불가 → Gather 방식 TSDF 및 CAS 기반 업데이트 확정 |
| `VK_KHR_buffer_device_address` | **YES** (`feature=YES`) | 128 MiB 초과 대용량 풀 확장 시 활용 가능 |
| `VK_KHR_shader_float16_int8` | **YES** (`fp16=YES`, `int8=YES`) | 셰이더 내부 `fp16`/`int8` 연산 가능 |
| `VK_KHR_16bit_storage` | **YES** | `float16_t`/`uint16_t` SSBO 저장 지원 |
| `VK_KHR_8bit_storage` | **NO** | `uint8_t` 직접 SSBO 인덱싱 불가 → `uint32_t` 패킹 필수 |
| `VK_KHR_timeline_semaphore` | **YES** (`feature=YES`) | 다중 프레임 파이프라이닝 가능 |
| `VK_EXT_memory_budget` | **YES** | 런타임 메모리 버짓 모니터링 가능 |

---

## 3. Adreno A623 Vulkan Compute 마이크로벤치마크 결과

모든 벤치마크는 GPU 하드웨어 타임스탬프(`vkCmdWriteTimestamp`, `52.0833 ns/tick`)와 호스트 벽시계(wall-clock)를 동시 측정했으며, 출력 버퍼 전체 비트 정합성 검증을 통과했다.

### 3.1 SSBO 스트리밍 대역폭 (`ssbo_copy.comp`, `uvec4` 16B 벡터화)

| 버퍼 크기 (총 트래픽) | 메모리 플래그 | Host 중앙값 | GPU 중앙값 | GPU 대역폭 | 검증 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 16 MiB × 2 (32 MiB) | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` | 3.658 ms | 2.412 ms | **13.912 GB/s** | PASS |
| 64 MiB × 2 (128 MiB) | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` | 11.194 ms | 9.883 ms | **13.580 GB/s** | PASS |

### 3.2 `atomicCompSwap` 경합 처리량 (`atomic_cas.comp`)

| 경합 시나리오 | 버킷 수 | 총 CAS 연산 | Host 중앙값 | GPU 중앙값 | GPU 처리량 | 평균 재시도/op | 검증 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Low Contention (분산 삽입) | 262,144 | 1,048,576 | 11.392 ms | 9.878 ms | **106.150 Mops/s** | 0.002 | PASS |
| Medium Contention (L2 적중) | 4,096 | 262,144 | 0.744 ms | 0.599 ms | **437.324 Mops/s** | 0.102 | PASS |
| High Contention (집중 경합) | 64 | 65,536 | 1.440 ms | 0.633 ms | **103.503 Mops/s** | 5.973 | PASS |

---

## 4. Phase 1~4 확정 설계 제약 (실측 기반)

1. **단일 SSBO 상한 128 MiB 준수**:
   - `Adreno623`의 `maxStorageBufferRange`가 `128 MiB`이므로, `VoxelBlock` 슬랩 풀 버퍼는 단일 바인딩당 `128 MiB` 이하로 제한한다.
   - `8×8×8` TSDF 블록 1개(`512` 복셀 × `8 B` = `4 KiB`) 기준 단일 `128 MiB` SSBO에 최대 `32,768`개 블록(`5 cm` 복셀 시 약 `2,097 m³` 체적)을 수용한다. 초과 시 다중 슬랩 버퍼 또는 `VK_KHR_buffer_device_address`로 확장한다.
2. **Gather 기반 TSDF 통합 고정 (`VK_EXT_shader_atomic_float = NO`)**:
   - 부동소수점 원자 연산 미지원이 확인되었다. TSDF/Color 통합은 블록당 스레드 할당 후 카메라 투영을 수행하는 Gather 방식으로 구현한다.
3. **32-bit 정렬 SSBO 패킹 (`VK_KHR_8bit_storage = NO`)**:
   - Color(`RGBA8`), Mask(`uint8`), Occupancy 상태 플래그는 `uint8_t` 배열이 아닌 `uint32_t` 패킹(`packUnorm4x8` / 비트 시프트)으로 SSBO에 저장한다.
4. **워크그룹 크기 128 / 256 기준 (`subgroupSize = 128`)**:
   - Adreno A623 서브그룹 크기가 `128`이므로, 1D 컴퓨트 셰이더는 `local_size_x = 128` 또는 `256`을 기본으로 사용한다.
   - `8×8×8 = 512` 복셀 블록 처리 시 워크그룹당 1블록(`local_size = 128` × 4루프 또는 `local_size = 256` × 2루프)이 `32 KiB` 공유 메모리 한도 안에서 서브그룹 점유율을 극대화한다.
5. **제로카피 UMA 버퍼 정책**:
   - CPU→GPU 업로드(Depth/Color/Mask 이미지)와 GPU→CPU 읽기(2D ESDF 슬라이스, 추출 메시)는 `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` 힙을 우선 사용하여 불필요한 스테이징 복사를 제거한다.
   - CPU 읽기 빈도가 높은 출력 버퍼(2D ESDF, 메시 버텍스)는 `HOST_CACHED` 플래그(`type[1]`)를 우선 검토한다.
6. **실측 대역폭 기반 프레임 버짓 검증**:
   - `13.6 GB/s` 실측 대역폭 기준, `640×480` Depth 프레임당 가시 TSDF 블록 2,000개 갱신(`2,000 × 4 KiB × 2(R/W) ≈ 16 MB`)은 순수 메모리 트래픽 기준 약 `1.2 ms` 수준이다.
   - 따라서 Phase 6 목표치(TSDF `15~30 Hz`, 2D ESDF `5~10 Hz`, Meshing `1~5 Hz`)는 Adreno A623 대역폭 범위 내에서 실현 가능하다.
7. **SPIR-V 컴파일러 이중 지원 (`glslc` + `glslangValidator`)**:
   - 타겟 보드에는 `glslangValidator`만, 호스트 Docker에는 `glslc`만 설치되어 있으므로 `QubloxShaders.cmake`의 자동 폴백 매크로를 유지한다.

---

## 5. Phase 0 완료 게이트 검증 결과

| 게이트 항목 | 결과 | 근거 |
| :--- | :---: | :--- |
| 타겟 Vulkan 역량 실측 리포트 작성 | **PASS** | 본 문서 (`qublox/docs/phase0_vulkan_report.md`) |
| 타겟(ARM64) 최소 Compute 테스트 및 벤치마크 | **PASS** | `ventuno-q` `Adreno623` (`ctest` 0.19s PASS, `qublox_phase0_bench` PASS) + `llvmpipe` PASS |
| 호스트(x86_64) 최소 Compute 테스트 및 벤치마크 | **PASS** | Docker `ros2_isaac_ros_dev:jazzy` `glslc` 빌드 + `llvmpipe` (`ctest` 0.16s PASS, `qublox_phase0_bench` PASS) |
| `qublox_core` CMake Export 및 `package.xml` | **PASS** | `cmake --install`로 `libqublox_core.a`, 헤더, `.spv`, `qublox_coreConfig.cmake` 정상 설치 확인 |

> [!NOTE]
> 후속 Phase 2(Vulkan 해시맵·TSDF 구현)에서 Validation Layer 에러 0건 게이트를 검증하려면 호스트 또는 타겟에 `vulkan-validationlayers` 패키지 설치가 필요하다.
