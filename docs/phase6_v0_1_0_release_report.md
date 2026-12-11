# Phase 6: Arduino VENTUNO Q 종단간 최적화 및 `v0.1.0` 릴리즈 리포트

본 문서는 `ROADMAP.md` Phase 6의 완료 산출물로서, Arduino VENTUNO Q (`Qualcomm Dragonwing QCS8275`, `Adreno A623`, `turnip Mesa 25.2.8`) 실기에서의 최종 실시간 프로파일, 60초 연속 소크 테스트(메모리·발열·스로틀링) 결과 및 `v0.1.0` 릴리즈 점검 내역을 기록한다.

---

## 1. Arduino VENTUNO Q (`Adreno623`) 최종 종단간 실측 성능

측정 조건: `640×480` Depth + Color + Dynamic Mask, `5 cm` 복셀, `6 m × 6 m × 3 m` 실내 방(`1,988` 활성 블록, `55,708` 삼각형), 주파수 분리 프로파일(TSDF/Color/Dynamic 매 프레임, 2D ESDF 1/3프레임, Mesh 1/10프레임).

| 단계 | Wall-Clock 중앙값 | GPU 타임스탬프 중앙값 | 목표 프로파일 대비 |
| :--- | :---: | :---: | :--- |
| **TSDF Depth** (매 프레임) | `3.88 ms` | `0.99 ms` | 30 Hz 목표 대비 여유 |
| **Color** (매 프레임) | `1.75 ms` | `0.46 ms` | 30 Hz 목표 대비 여유 |
| **Dynamic Occ + Decay** (매 프레임) | `7.35 ms` | - | 30 Hz 목표 대비 여유 |
| **2D ESDF Slice** (매 3프레임, 결합) | `4.42 ms` | `2.26 ms` | 10 Hz 목표 대비 여유 |
| **Marching Cubes Mesh** (매 10프레임, `55,708` 삼각형) | `30.01 ms` | `12.80 ms` | 3 Hz 목표 대비 여유 |
| **결합 파이프라인 실효 처리량** | **`17.36 ms` (`57.61 FPS`)** | - | **30 Hz (`33.3 ms`) 버짓 1.9배 여유 달성** |

---

## 2. 60초 연속 고부하 소크 테스트 (메모리·발열·스로틀링)

`./build/qublox_core/qublox_e2e_bench --soak-sec 60` 실기 실행 결과:

- **총 처리 프레임**: `3,342` 프레임 (`60.0 s`, 평균 **`55.69 FPS`**)
- **구간별 FPS 안정성**: `56.07` → `56.85` → `53.72` → `56.74` → `54.36 FPS` (열 스로틀링 미발생)
- **프로세스 메모리 상한 (`VmRSS`)**: **`175.49 MiB` ~ `175.49 MiB`** (`0.00 MiB` 증가 — 메모리 누수 0)
- **온도 변화 (`thermal_zone`)**:
  - `gpuss-0-thermal`: `36.2 °C` → `36.2 °C` (`+0.0 °C`)
  - `ddrss-1-thermal`: `36.5 °C` → `36.5 °C` (`+0.0 °C`)
  - `cpu-0-0-0-thermal`: `36.9 °C` → `37.7 °C` (`+0.8 °C`)
  - `nsp-0-0-1-thermal`: `36.2 °C` → `36.2 °C` (`+0.0 °C`)

> [!NOTE]
> 1시간(3,600초) 장기 소크 테스트는 타겟 보드에서 `./build/qublox_core/qublox_e2e_bench --soak-sec 3600` 명령으로 동일하게 실행할 수 있다. 타겟에는 `libqnn-dev 2.49.0` 및 `qairt-libs 2.49.0`이 설치되어 있으나 사전학습 세그멘테이션 가중치는 BYOW 원칙상 미포함이므로, 실제 NPU 모델 동시 구동 시 LPDDR5 대역폭 경합은 사용자 세그멘테이션 노드 연동 후 실측한다.

---

## 3. `v0.1.0` 릴리즈 점검 체크리스트

- [x] `qublox_core` 순수 C++20 / Vulkan 1.2 Compute 24종 SPIR-V 셰이더 구현 완료
- [x] `ros2/` 6개 패키지 (`qublox_msgs`, `qublox_ros_common`, `qublox_ros`, `qublox_nav2`, `qublox_rviz_plugin`, `qublox_examples`) 구현 및 `colcon build` 검증 완료
- [x] 호스트(`x86_64`, Docker `llvmpipe`) `ctest` `5/5` PASS (`2.15 s`) 및 `colcon build` `7/7` PASS (`19.5 s`)
- [x] 타겟(`ventuno-q`, `Adreno623` Turnip) `ctest` `5/5` PASS (`5.35 s`), `colcon build` `6/6` PASS (`1m 34s`), 60초 소크 테스트 `55.69 FPS` / `VmRSS` 누수 0 확인
- [x] NVIDIA `quickstart` `rosbag` 종단간 재생(`320×312` 2D ESDF 슬라이스, `98,893` 삼각형 메시, `21 MiB` PLY 저장) 확인
- [x] Apache License 2.0 `LICENSE`, `NOTICE` (NVIDIA / ETH Zurich 고지), `docs/byow_npu_guide.md` 및 Phase 0~6 실측 리포트 구비
