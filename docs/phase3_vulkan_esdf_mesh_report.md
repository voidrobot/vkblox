# Phase 3: Vulkan Compute 3D/2D ESDF·Marching Cubes·2D 전처리 리포트

본 문서는 `ROADMAP.md` Phase 3의 완료 산출물로서, 원본 `reference/nvblox` (`esdf_integrator.cu`, `mesh_integrator.cu`, `marching_cubes_table.h`) 대조 기반 Vulkan Compute 구현과 호스트(`x86_64`)·타겟(`ventuno-q` `Adreno623`) 검증 결과를 기록한다.

---

## 1. 구현 산출물

- **Vulkan 3D/2D ESDF 병렬 스윕 (`shaders/esdf/`)**:
  - `esdf_init.comp`: 원본 `TsdfSiteFunctor` 사이트 초기화 (`observed`, `is_inside`, `is_site`).
  - `esdf_sweep_block.comp`: 공유 메모리 `8×8×8` (`8 KiB`) 로드 후 X→Y→Z 3축 양방향 블록 스윕.
  - `esdf_propagate_neighbors.comp`: 6면 인접 블록 해시맵 조회 및 경계 `parent_direction` 전파.
  - `esdf_slice_2d.comp`: `[slice_min_z_m, slice_max_z_m]` 구간의 2D ESDF 코스트맵 슬라이스 추출.
- **Vulkan Marching Cubes (`shaders/mesh/`, `include/qublox/mesh/marching_cubes_table.hpp`)**:
  - 원본 `marching_cubes_table.h` 256×16 룩업 테이블 SSBO 업로드, 블록 경계 8개 인접 블록 샘플링.
  - `marching_cubes_count.comp` → GPU Exclusive Prefix-Sum → `marching_cubes_emit.comp` (선형 보간, 외적 단위 노멀, `ColorPool` RGBA8).
  - `io::write_triangle_mesh_ply`: 버텍스·노멀·RGB·삼각형 페이스 표준 ASCII PLY 출력.
- **Vulkan 2D 이미지 전처리 (`CUDA NPP` 대체, `shaders/image/`)**:
  - `depth_preprocess.comp`: 깊이 범위 클램핑 + min-valid 다운샘플링.
  - `mask_morph.comp`: 32-bit 패킹 바이너리 마스크 팽창(Dilate)/침식(Erode) (`VK_KHR_8bit_storage=NO` 호환).
- **C++20 통합 API 및 회귀 테스트**:
  - `include/qublox/gpu/vk_esdf_mesh.hpp`, `src/gpu/vk_esdf_mesh.cpp`, `tests/test_vk_esdf_mesh.cpp`.

---

## 2. 검증 결과

| 테스트 항목 | 호스트 (`x86_64`, `llvmpipe`) | 타겟 (`ventuno-q`, `Adreno623` Turnip) |
| :--- | :--- | :--- |
| 3D ESDF & 2D 슬라이스 (`SyntheticPlane`, `34,904` 복셀 / `2,160` 2D 셀) | **PASS** (`mean_3d = 0.00000 m`, `max_3d = 0.00000 m`, `max_2d = 0.00000 m`, 6회 전파 수렴) | **PASS** (**GPU `5.95 ms`**, `mean_3d = 0.00000 m`, `max_3d = 0.00000 m`, `max_2d = 0.00000 m`) |
| GPU Marching Cubes (`SyntheticPlane`, `3,626` 삼각형) | **PASS** (`max_z_dev = 0.00000 m`, 단위 노멀, PLY 출력 일치) | **PASS** (**GPU `0.96 ms`**, `max_z_dev = 0.00000 m`, 단위 노멀, PLY 출력 일치) |
| 3DMatch (`seq-01`, 5 프레임) 3D ESDF + Marching Cubes | **PASS** (`esdf_mean_err = 0.0000 m`, `32,625` 삼각형 추출, 유한 좌표 검증) | (호스트 데이터셋 전용) |
| 2D 전처리 (`depth_preprocess` + `mask_morph` dilate/erode) | **PASS** | **PASS** |
| 전체 CTest 스위트 (`4/4`) | **PASS** (`2.40 s`) | **PASS** (`9.32 s`) |
