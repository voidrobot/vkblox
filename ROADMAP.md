# qublox 개발 로드맵 및 마일스톤

본 문서는 `qublox` 코어 라이브러리(`nvblox` CUDA → Vulkan Compute 이식)의 단계별 개발 계획, 검증 게이트 및 리스크 대응 전략을 정의한다.

---

## 1. 설계 원칙 및 단계 배치 전략

1. **리스크 선행 검증**: 구현 착수 전에 타겟 보드(Arduino VENTUNO Q, Adreno A623, 업스트림 Ubuntu)의 실제 Vulkan 드라이버 버전, 지원 확장, 컴퓨트 처리량 및 UMA 메모리 특성을 먼저 실측한다.
2. **코어 우선 격리**: ROS 2, Nav2, QNN 추론 파이프라인은 본 로드맵 범위에서 제외하고, 순수 C++ / Vulkan Compute 코어 완성에 집중한다.
3. **주파수 분리 목표**: 임베디드 GPU(Adreno A623)의 대역폭 제약을 반영하여, TSDF 통합(고주파)과 ESDF/Meshing(저주파)을 비동기·분할 갱신하는 현실적 성능 목표를 기준으로 삼는다.
4. **이중 백엔드 함정 회피**: CPU 백엔드는 정합성 검증용 간결한 오라클로만 유지하고, 성능 최적화 역량은 Vulkan Compute 백엔드에 집중한다.

---

## 2. 마일스톤 개요

```mermaid
flowchart LR
    P0["Phase 0<br/>타겟 Vulkan 실측<br/>및 설계 동결"] --> P1["Phase 1<br/>코어 데이터 모델 및<br/>CPU 레퍼런스 오라클"]
    P1 --> P2["Phase 2<br/>Vulkan 해시맵 및<br/>TSDF/Color 통합"]
    P2 --> P3["Phase 3<br/>Vulkan ESDF 스윕<br/>및 Marching Cubes"]
    P3 --> P4["Phase 4<br/>동적/Freespace 레이어<br/>및 2D 마스크 API"]
    P4 --> P5["Phase 5<br/>VENTUNO Q 최적화<br/>및 v0.1.0 릴리즈"]
```

---

## 3. 단계별 상세 계획

### Phase 0: 타겟 Vulkan 역량 실측 및 코어 설계 동결

가장 높은 불확실성인 VENTUNO Q의 Linux Vulkan 드라이버 환경을 먼저 검증하고 코어 메모리 규약을 확정한다.

- **핵심 작업**:
  - Arduino VENTUNO Q(Ubuntu)에서 `vulkaninfo` 수집: Vulkan API 버전, 드라이버 스택(Mesa Turnip vs Qualcomm 독점 드라이버), `maxComputeWorkGroupInvocations`, `subgroupSize`, `HOST_VISIBLE | DEVICE_LOCAL` 힙 크기, `VK_EXT_external_memory_dma_buf` 및 `VK_EXT_shader_atomic_float` 지원 여부 확인.
  - 최소 Vulkan Compute 마이크로벌치마크 작성: SSBO 읽기/쓰기 대역폭, `atomicCompSwap` 경합 처리량 측정.
  - CMake + SPIR-V(`glslc`) 크로스/네이티브 빌드 체계 및 C++20 프로젝트 골격 구축.
  - Replica / Redwood 등 공개 RGB-D 벤치마크 데이터셋 로더 규격 확정.
- **완료 게이트**:
  - VENTUNO Q 타겟 환경의 Vulkan 역량 실측 리포트 작성 완료.
  - 개발 호스트(x86_64) 및 타겟(ARM64) 모두에서 최소 Compute 셰이더 실행 및 단위 테스트 통과.
- **주요 리스크 및 대응**:
  - *리스크*: 타겟 드라이버가 `VK_KHR_buffer_device_address` 또는 float atomic을 미지원할 수 있다.
  - *대응*: 블록 풀 인덱스(`uint32_t`) 기반 어드레싱과 Gather 방식 TSDF 커널을 기본 규격으로 채택하여 확장 의존성을 최소화한다.

---

### Phase 1: 코어 데이터 모델 및 CPU 레퍼런스 오라클

GPU 커널 포팅 전, 수치 검증 기준선이 될 미들웨어 독립 C++ 데이터 모델과 CPU 레퍼런스 파이프라인을 구축한다.

- **핵심 작업**:
  - 핵심 타입 정의: `Camera`, `Lidar`, `Transform(SE3)`, `DepthImage`, `ColorImage`, `MaskImage`.
  - 희소 볼류메트릭 맵 구조 구현: `VoxelBlock` ($8 \times 8 \times 8$), `BlockIndex(int32x3)`, `Layer<BlockType>` (TSDF, Color, ESDF).
  - CPU 레퍼런스 파이프라인 구현: 뷰 프러스텀 기반 블록 할당, Projective TSDF 통합, 2D/3D ESDF 계산, 기본 2D ESDF 슬라이스 추출.
  - 오프라인 데이터셋 재생기 및 스냅샷 직렬화(PLY/NPZ 등 검증용 덤프) 구현.
- **완료 게이트**:
  - Replica/Redwood 시퀀스 입력 시 CPU 레퍼런스 TSDF/ESDF 출력이 정상 재구성된다.
  - 이후 GPU 백엔드가 비교할 골든 테스트 픽스처(Golden Fixtures) 생성 완료.

---

### Phase 2: Vulkan Compute 코어 — 블록 해시맵 및 TSDF/Color 통합

`stdgpu`와 `Thrust`를 대체하는 Vulkan Compute 핵심 프리미티브를 구현하고, 3D TSDF/Color 퓨전을 GPU로 이전한다.

- **핵심 작업**:
  - **Vulkan 실행 컨텍스트**: 디바이스 초기화, Compute Queue, Descriptor 관리, UMA 우선 메모리 할당자, 명령 버퍼/동기화 래퍼.
  - **GPU 병렬 프리미티브 (`Thrust` 대체)**: Parallel Prefix-Sum(Scan), Stream Compaction, Unique/Deduplication 컴퓨트 셰이더.
  - **GPU 블록 해시맵 (`stdgpu` 대체)**: 고정 크기 `VoxelBlock` 슬랩 풀 + `uint32_t` 슬롯 인덱스 기반 Open-Addressing 해시 테이블(`atomicCompSwap`).
  - **뷰 프러스텀 블록 탐색 및 동적 할당**: 깊이 이미지 기반 가시 블록 식별 → 중복 제거 → 슬랩 풀 할당 및 해시맵 등록.
  - **Projective TSDF & Color 통합 커널**: 워크그룹(예: $8 \times 8 \times 8$ 또는 타겟 최적 타일) 단위 Gather 방식 통합 및 가중치 갱신.
  - **블록 축출(Decay / Eviction)**: 장시간 미관측 블록 또는 로봇 반경 외 블록 회수(Free-list 반환) 메커니즘.
- **완료 게이트**:
  - CPU 레퍼런스 대비 TSDF 거리·가중치 오차가 허용 임계치(예: `1e-4` 이내)를 만족한다.
  - 1,000 프레임 이상 연속 입력에서 해시맵 로드 팩터 초과, 메모리 누수, Vulkan Validation Layer 에러가 0건이다.

---

### Phase 3: Vulkan Compute — 3D/2D ESDF 전파 및 Marching Cubes 메시 추출

내비게이션 코스트맵과 3D 시각화에 필수적인 거리 필드 계산 및 메시 추출 커널을 구현한다.

- **핵심 작업**:
  - **ESDF 2D 슬라이스 및 3D 병렬 스윕**: `nvblox`의 블록 단위 ESDF 갱신(Block-wise Sweep + 블록 간 경계 전파)을 Vulkan Compute 다중 패스로 구현.
  - **2D 코스트맵 슬라이싱 API**: 지정 높이 구간(`[min_z, max_z]`)에서 2D 거리 격자 버퍼 추출.
  - **GPU Marching Cubes**: 활성 TSDF 블록 대상 삼각형 수 카운트 → Prefix-Sum 오프셋 계산 → 버텍스/노멀/색상 버퍼 Compaction 출력.
  - **경량 이미지 전처리 커널 (`CUDA NPP` 대체)**: 깊이/마스크 리사이즈, 클램핑, 모폴로지 침식/팽창 셰이더.
- **완료 게이트**:
  - CPU 레퍼런스 대비 2D/3D ESDF 거리 오차가 복셀 해상도 기준 허용 범위 내 일치한다.
  - 추출된 메시(PLY)를 외부 뷰어에서 육안 및 위상(NaN/비정상 법선 0건) 검증 완료.

---

### Phase 4: 동적 환경 대응 및 BYOW 2D 마스크 API

동적 객체(사람 등)에 의한 잔상(Ghosting)을 제거하고 외부 NPU 추론 결과와 결합할 표준 인터페이스를 완성한다.

- **핵심 작업**:
  - **BYOW 2D 마스크 입력 API**: 외부에서 생성한 2D 이진/클래스 마스크 버퍼(`MaskImage`)를 TSDF/Occupancy 통합 단계에 주입하는 C++ API 구현.
  - **Occupancy 및 Freespace 레이어**: `nvblox`의 정적/동적 분리 구조에 대응하는 Occupancy 확률 갱신 및 Freespace 판정 커널 구현.
  - **동적 객체 잔상 억제**: 마스크 영역의 정적 TSDF 오염 차단 및 별도 동적 레이어 고속 감쇠(Decay) 처리.
  - **DMA-BUF 외부 메모리 임포트 훅**: `VK_EXT_external_memory_dma_buf` 기반 외부 버퍼 바인딩 인터페이스(지원 환경에서 제로카피 경로 활성화).
- **완료 게이트**:
  - 동적 객체가 포함된 RGB-D + 마스크 테스트 시퀀스에서 정적 맵 잔상 제거 및 2D ESDF 실시간 반영 검증 완료.

---

### Phase 5: Arduino VENTUNO Q 최적화 및 `v0.1.0` 코어 릴리즈

실제 타겟 보드에서 장기 안정성과 실시간 처리 프로파일을 검증하고 오픈소스 초기 릴리즈를 공개한다.

- **핵심 작업**:
  - **Adreno A623 프로파일링 및 튜닝**: 워크그룹 크기, 레지스터 점유율, 셰이더 배리어 최소화, 서브그룹 연산 최적화.
  - **비동기 주파수 분리 프로파일 확정**:
    - 1차 목표 프로파일(5 cm 복셀, 640×480 Depth, 최대 통합 거리 5 m 기준): TSDF 통합 15~30 Hz, 2D ESDF 슬라이싱 5~10 Hz, Meshing 1~5 Hz (Phase 0 실측 결과에 따라 목표치 보정).
  - **장기 내구성 테스트**: 1시간 이상 연속 매핑 + 블록 축출(Sliding Window) 시 메모리 사용량 상한 유지 및 발열/스로틀링 측정.
  - **릴리즈 패키징**: 빌드 가이드, API 문서, 벤치마크 리포트, Apache 2.0 `LICENSE` / `NOTICE` 점검 및 `v0.1.0` 태그 공개.
- **완료 게이트**:
  - Arduino VENTUNO Q 실기에서 목표 프로파일(TSDF/ESDF 프레임 시간 및 메모리 상한) 달성 및 벤치마크 리포트 공개.
  - Vulkan Validation Layer 클린 통과 및 CI(호스트 GPU 또는 소프트웨어 Vulkan `lavapipe` 기반 회귀 테스트) 구축 완료.

---

## 4. 핵심 기술 리스크 요약표

| 리스크 항목 | 영향도 | 대응 전략 |
| :--- | :---: | :--- |
| Adreno Linux Vulkan 드라이버의 확장 미지원 또는 컴파일러 버그 | 상 | Phase 0 실측 선행, Core Vulkan 1.2 기능 위주 설계, Validation Layer 상시 검증 |
| `stdgpu` 대체 GPU 해시맵의 높은 로드 팩터 및 동시 삽입 경합 | 상 | 2배수 리해싱 또는 고정 버짓 + 블록 축출(Decay) 병행, 프러스텀 단계 사전 중복 제거 |
| Adreno A623 대역폭 한계로 인한 전 파이프라인 30 Hz 미달 | 중 | TSDF / ESDF / Meshing 갱신 주기 분리 및 로컬 슬라이딩 윈도우 반경 제한 |
| 호스트 CI 환경에 물리 GPU 부재 | 중 | Mesa `lavapipe` 소프트웨어 Vulkan 드라이버로 기능 회귀 테스트 자동화 |
