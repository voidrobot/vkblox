# Phase 4: 동적 환경 대응·Freespace·BYOW 마스크 API 리포트

본 문서는 `ROADMAP.md` Phase 4의 완료 산출물로서, 원본 `reference/nvblox` (`OccupancyIntegrator`, `OccupancyDecayIntegrator`, `FreespaceIntegrator`) 대조 기반 Vulkan Compute 구현과 `VK_EXT_external_memory_dma_buf` 제로카피 임포트 훅 검증 결과를 기록한다.

---

## 1. 구현 산출물

- **동적 Occupancy / 고속 감쇠 / Freespace / 결합 ESDF 셰이더 (4종 추가, 누적 22종 SPIR-V)**:
  - `shaders/integrators/occupancy_integrate.comp`: BYOW 2D 마스크 영역(`mask > 0`)의 동적 객체 점유 `log_odds` 업데이트 (`p_occ = 0.7`, `p_free = 0.3`, `[0.01, 0.99]` 클리핑).
  - `shaders/integrators/occupancy_decay.comp`: `p_occ_decay = 0.4`, `p_free_decay = 0.55`로 `log_odds = 0.0` (`p = 0.5`) 선형 감쇠.
  - `shaders/integrators/freespace_update.comp`: `max_tsdf_dist = 0.15 m`, `min_duration_freespace = 1000 ms`, `min_consec_occ_reset = 2000 ms` 상태 머신.
  - `shaders/esdf/esdf_init_combined.comp`: 정적 TSDF (고신뢰 Freespace 제외) + 동적 Occupancy (`log_odds > 0`) 결합 ESDF 사이트 초기화.
- **`VK_EXT_external_memory_dma_buf` 제로카피 임포트 훅**:
  - `VulkanContext::import_dmabuf_storage_buffer(int dmabuf_fd, VkDeviceSize size)` (`src/vulkan/vk_context.cpp`): 디바이스 생성 시 `VK_KHR_external_memory`, `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf` 자동 활성화 및 `vkGetMemoryFdPropertiesKHR` 기반 DMA-BUF 임포트 지원.
- **C++20 API 및 회귀 테스트**:
  - `include/qublox/gpu/vk_dynamic_mapper.hpp`, `src/gpu/vk_dynamic_mapper.cpp`, `tests/test_vk_dynamic.cpp`.

---

## 2. 검증 결과

| 검증 항목 | 호스트 (`x86_64`, `llvmpipe`) | 타겟 (`ventuno-q`, `Adreno623` Turnip) |
| :--- | :--- | :--- |
| 고신뢰 Freespace 전이 (`t > 1000 ms`) | **PASS** (`75,856` 복셀 전이) | **PASS** (`75,856` 복셀 전이) |
| BYOW 마스크 정적 TSDF 오염 차단 | **PASS** (`z = 1.525 m` 정적 TSDF 자유 공간 유지) | **PASS** |
| 동적 Occupancy 탐지 + 결합 ESDF 반영 | **PASS** (`428` 복셀 탐지, `z = 1.525 m` ESDF `0.0 m`) | **PASS** (`428` 복셀 탐지) |
| 객체 퇴장 후 고속 감쇠 + ESDF 자유 공간 회복 | **PASS** (`dyn_occ = 0`, ESDF `1.500 m` 회복) | **PASS** (`dyn_occ = 0`, ESDF `1.500 m` 회복) |
| `VK_EXT_external_memory_dma_buf` 활성화 | **ON** (`dmabuf_enabled = YES`) | **ON** (`dmabuf_enabled = YES`) |
| 전체 CTest 스위트 (`5/5`) | **PASS** (`2.58 s`) | **PASS** (`10.17 s`) |
