# Phase 2: Vulkan Compute GPU 해시맵·프리미티브 및 TSDF/Color 통합 리포트

본 문서는 `ROADMAP.md` Phase 2의 완료 산출물로서, `stdgpu`와 `Thrust`를 대체하는 Vulkan 1.2 Compute 파이프라인 설계 및 호스트(`x86_64`)·타겟(`ventuno-q` `Adreno623`) 실측 검증 결과를 기록한다.

---

## 1. 구현 아키텍처 요약

- **Lock-free GPU 블록 해시맵 (`stdgpu` 대체)**:
  - 3D 블록 좌표 `(bx, by, bz) ∈ [-512, +511]^3`를 단일 30-bit 키(`uint32_t`)로 패킹하고, 단일 `atomicCompSwap`으로 슬롯 소유권을 원자적으로 획득한다(SIMT 스핀 대기 및 데드락 원천 배제, `VK_KHR_shader_atomic_int64` 비의존).
  - 고정 크기 슬랩 풀(`max_blocks = 16,384` × `4 KiB` = `64 MiB < Adreno 128 MiB maxStorageBufferRange`) + `block_decay.comp` 슬라이딩 윈도우 축출 및 GPU 프리리스트(`free_slots[]`) 재활용으로 프레임당 `vkAllocateMemory` 0회.
- **GPU 병렬 프리미티브 (`Thrust` 대체)**:
  - Blelloch 2-레벨 워크그룹 Exclusive Prefix-Sum (`prefix_sum_block.comp`, `prefix_sum_add.comp`, `local_size_x = 256`) + `stream_compact.comp`.
- **원본 `nvblox` 정렬 TSDF/Color 파이프라인**:
  - `raycast_alloc.comp` (3D Amanatides-Woo DDA 희소 할당, `stride = 4`) → `hash_mark_visible.comp` → Prefix-Sum + Compaction → `tsdf_integrate.comp` (워크그룹당 1블록, `256 × 2 = 512` 복셀 Gather, 6종 `WeightingFunction`, `fuse → clip`) → `color_integrate.comp` (지수 필터 `alpha = 0.8`, 32-bit `RGBA8` 패킹).

---

## 2. 검증 결과

| 테스트 항목 | 호스트 (`x86_64`, `llvmpipe`) | 타겟 (`ventuno-q`, `Adreno623` Turnip) |
| :--- | :--- | :--- |
| `test_gpu_prefix_sum_exact` (`N = 32,768`) | **PASS** (CPU `exclusive_scan`과 100% 비트 일치) | **PASS** (100% 비트 일치) |
| `SyntheticPlane` (3회 누적 + 마스크, TSDF + Color) | **PASS** (`148 == 148` 블록, `33,254` 복셀, `max_dist_err = 0.000000 m`, `color_checked = 14,987`) | **PASS** (`max_dist_err = 0.000000 m`, `max_weight_err = 0.000000`) |
| `3DMatch_5frames` (`seq-01`) CPU vs GPU | **PASS** (`983 == 983` 블록, `175,069` 복셀 `cpu_only = 0`, `99.999429%`가 `< 1e-4 m`, `mean_dist_err = 0.000000 m`) | (호스트 데이터셋 전용; 타겟 미복사 원칙) |
| `1,000` 프레임 연속 통합 + 슬라이딩 윈도우 축출 | **PASS** (`avg = 0.471 ms`, `overflow = 0`, `evicted = 16,506`) | **PASS** (**GPU 평균 `1.019 ms/frame`**, `overflow = 0`, `evicted = 16,506`, 최종 활성 블록 `588`) |

> [!NOTE]
> `VK_LAYER_KHRONOS_validation` 런타임 검증은 호스트·타겟 모두 `vulkan-validationlayers` 미설치로 미수행 상태이다. 패키지 설치 시 `test_vk_tsdf`의 `enable_validation = true` 경로가 자동 활성화된다.
