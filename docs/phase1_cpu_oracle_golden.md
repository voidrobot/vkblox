# Phase 1: `qublox_core` 데이터 모델 및 CPU 레퍼런스 오라클 골든 기준선

본 문서는 `ROADMAP.md` Phase 1의 완료 산출물로서, 원본 `reference/nvblox` (`5bd2d73`) 1차 소스와 대조·정렬한 데이터 계약과 CPU 레퍼런스 오라클 실측 기준선을 기록한다.

---

## 1. 원본 `nvblox` 대조 확정 데이터 계약 (CPU ↔ Vulkan `std430` 공용)

| 항목 | 원본 `nvblox` 규약 | `qublox_core` 확정 구현 |
| :--- | :--- | :--- |
| `VoxelBlock` 선형 인덱싱 | `voxels[x][y][z]` (`x` major, `z` minor) | `(vx * 8 + vy) * 8 + vz` |
| `TsdfVoxel` | `8 B`: `{ float distance; float weight; }` | `alignas(8)` 8 B 동일 |
| `ColorVoxel` | RGB + `float weight` | `alignas(8)` 8 B (`uint32_t rgba_packed` + `float weight`, `VK_KHR_8bit_storage=NO` 대응) |
| 블록 할당 (`ViewCalculator`) | `raycast_subsampling_factor = 4`, 3D DDA 레이캐스팅 | `allocate_blocks_in_view_raycast` (3D Amanatides-Woo DDA) |
| TSDF 융합·절단 | 원시 projective SDF 가중 평균(`fuse`) 후 `[-trunc, +trunc]` 절단(`clip`) | 동일 (`fuse → clip`) |
| 가중치 함수 | 6종 (`kInverseSquareWeight` 기본), `max_weight = 5.0`, `max_dist = 7.0 m` | `WeightingFunctionType` 6종 및 동일 기본값 |
| Color 융합 | 지수 필터 (`alpha = 0.8`), `max_weight = 5.0` | 동일 지수 필터 |
| ESDF 사이트 및 거리 | `is_inside = (d <= 0)`, `is_site = is_inside && |d| <= 1.0 vox`, unsigned | 동일 사이트 조건 + Felzenszwalb-Huttenlocher Exact 3D EDT |

---

## 2. 공개 RGB-D 시퀀스 CPU 오라클 골든 기준치 (원본 정렬 후)

공통 설정: `voxel_size = 0.05 m`, `truncation_distance_vox = 4.0` (`0.20 m`), `max_integration_distance_m = 5.0 m`, `weighting_type = kInverseSquareWeight`, `max_weight = 5.0`, `raycast_subsampling_factor = 4`, `slice_z = [0.1, 1.5] m`.

| 지표 | `3dmatch` (`seq-01`, 5 프레임) | `tum` (`rgbd_dataset_freiburg1_desk`, 30 프레임) |
| :--- | :---: | :---: |
| TSDF 할당 블록 수 (DDA 희소) | `983` (기존 프러스텀 AABB `2,085` 대비 -53%) | `204` (기존 프러스텀 AABB `2,684` 대비 -92%) |
| Color 할당 블록 수 | `411` | `163` |
| TSDF 관측 복셀 수 | `175,069` | `31,201` |
| 누적 TSDF 갱신 횟수 | `360,552` | `340,818` |
| TSDF 관측 거리 평균 | `0.1384 m` | `0.0868 m` |
| 2D ESDF 슬라이스 크기 | `136 × 72` | `96 × 56` |
| 2D ESDF 관측 셀 수 | `1,873` | `3,513` |
| 2D ESDF 최소 / 최대 거리 | `0.0000 m` / `1.4027 m` | `0.0000 m` / `0.8803 m` |
| PLY 표면 버텍스 수 | `9,766` | `2,732` |
