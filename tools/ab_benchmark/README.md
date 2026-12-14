# `qublox` vs `nvblox` 정량적 A/B 벤치마크 도구 (`tools/ab_benchmark`)

단일 골든 입력 `rosbag`을 `nvblox`(호스트 RTX)와 `qublox`(타겟 보드 또는 호스트)에 동일하게 재생하여, 폐루프 비결정론(보행자 타이밍·플래너 난수)을 배제한 **셀 단위 공간·기하·동적 오차**를 자동 채점하는 도구 모음이다.

## 구성 파일

| 파일 | 역할 |
| :--- | :--- |
| `run_ab_replay.sh` | 격리된 `ROS_DOMAIN_ID=42`에서 골든 `rosbag`을 `--rate` 속도로 재생하고 출력 스냅샷 및 타겟 부하(`CPU%`, `RSS`, `IpReasmFails`) 수집 |
| `record_ab_outputs.py` | `combined_map_slice`, `mesh`, `dynamic_occupancy_layer`, `dynamic_depth_frame_overlay`를 시뮬레이션 타임스탬프와 함께 `.npz`/`.json`으로 저장 |
| `evaluate_ab_metrics.py` | 동일 타임스탬프 페어링 후 **2D ESDF IoU / MAE / RMSE / P95**, **3D Mesh Symmetric Chamfer Distance**, **동적 보행자 무게중심 오차**, **Depth Overlay MAE** 계산 및 ESDF 오차 히트맵 PNG 생성 |
| `test_evaluate_ab_metrics.py` | 합성 데이터 기반 `evaluate_ab_metrics.py` 단위 테스트 |

## 실행 방법

```bash
# 1) 채점기 단위 테스트
python3 qublox/tools/ab_benchmark/test_evaluate_ab_metrics.py

# 2) nvblox 베이스라인 리플레이 (1.0x, 60초)
./qublox/tools/ab_benchmark/run_ab_replay.sh \
  --bag dataset/ab_golden_corridor --backend nvblox --rate 1.0 --duration 60 --out temp/ab_run_nvblox

# 3) qublox 타겟 보드 리플레이 (1.0x 및 1.5x 스트레스)
./qublox/tools/ab_benchmark/run_ab_replay.sh \
  --bag dataset/ab_golden_corridor --backend qublox --target ventuno-q --rate 1.0 --duration 60 --out temp/ab_run_qublox

./qublox/tools/ab_benchmark/run_ab_replay.sh \
  --bag dataset/ab_golden_corridor --backend qublox --target ventuno-q --rate 1.5 --duration 40 --out temp/ab_run_qublox_1_5x

# 4) 정량 채점 및 오차 히트맵 생성
python3 qublox/tools/ab_benchmark/evaluate_ab_metrics.py \
  --ref temp/ab_run_nvblox --cand temp/ab_run_qublox \
  --heatmap temp/ab_esdf_diff_heatmap.png --out temp/ab_metrics_report.json
```
