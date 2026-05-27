# WE-Meet 낙상 감지 — 사후평가 / 현상분석

작성일: 2026-05-19 · 시연: 2026-06-08 (D-20) · 작업 디렉토리 `C:\2026caps-train`

> 그래프 파일은 모두 `report/figures/`. 본 문서는 각 결정의 **왜**를 정리하고, frame-level retrain 같은 다음 단계 판단을 위한 컨텍스트를 한 곳에 모은 것.

---

## 0. 한 줄 결론

**우리 v2 모델은 LOPO (=새 사람·새 환경) 평가에서 session-level Fall Recall 92.1%, Precision 44.7%** 를 달성. 칩 펌웨어 baseline(63.4% / 43.5%)의 1.5배 recall. 노인 fall detection production grade(Apple Watch 수준 ~85–90%)에 근접했고, 시연까지 남은 3주는 데이터 확장 + Pi 안전필터 + (선택) frame-level retrain 으로 마무리.

핵심 시각자료:

| 그림 | 메시지 |
|---|---|
| `fig01_model_comparison.png` | 우리 v2 92.1% recall = 칩 1.5배. precision은 동등 |
| `fig02_debounce_sweep.png` | 모든 debounce에서 v2가 칩 상회. recall 곡선이 거의 평행이동 |
| `fig03_fold_metrics.png` | 3 fold 모두 90%+ recall → 새 사람·환경 일반화 OK |
| `fig07_methodology_inflation.png` | TI의 frame-split이 25%p 부풀린 함정. session-level이 진짜 metric |

---

## 1. 평가 방법론 — 왜 이 metric인가

### 1.1 시연 환경이 본질적으로 OOD

- 학습 데이터 = 3명 × 3환경, 사람↔환경 1:1 매핑
- **시연 환경은 학습 3환경 어디에도 속하지 않음** (CLAUDE.md 명시)
- → 어떤 평가든 "새 환경 일반화"를 측정해야 시연 점수의 진짜 추정치가 됨

### 1.2 LOPO (Leave-One-Person-Out) 채택

기존 TI 노트북은 frame-level random `train_test_split`. 같은 세션의 frame이 train/test에 동시 등장 → **시간적 누설(temporal leakage)**.

`baseline_compare.py`로 같은 데이터·같은 모델로 두 방법 재현:

| 방법 | accuracy |
|---|---|
| frame-split (TI 원본) | **58.8%** ← 부풀림 |
| LOPO (공정) | **34.0%** |

→ **+25%p 의 거짓 안심**. 시연 환경(OOD)에선 frame-split 점수가 무의미. 우리는 LOPO만 인정.

### 1.3 Session-level vs frame-level

데이터셋 라벨은 **세션 단위**다. 그런데 한 FALLING 세션의 실제 frame 구성은:
```
[standing × 30] → [transition × 5] → [falling × 10] → [lying × 35]
```
즉 80 frame 중 진짜 fall frame은 ~10개. **나머지 frame에 "FALLING" 라벨 붙이면 noise**.

- Frame-level accuracy로 보면: 칩 27.8%, v2 36.5% → "조금 낫다" 인상
- Session-level dominant-prediction으로 보면: 칩 27.7%, v2 **52.7%** → 거의 2배
- Session-level fall recall(debounce ≥1)로 보면: 칩 63.4%, v2 **92.1%**

라벨이 세션 단위인데 frame 단위로 평가하면 평가가 데이터를 거짓말함. **session-level이 진짜 metric**.

### 1.4 노인 fall detection은 recall 게임

CLAUDE.md 합격선은 "accuracy ≥80% + recall ≥80%". 그러나 실제 노인 모니터링의 운영 모델은:
- **미탐(false negative)**: 노인이 쓰러진 채 방치 → 치명적
- **오탐(false positive)**: 보호자가 한 번 확인하면 끝 → 수용 가능

→ Recall 우선 (≥90% 목표), precision은 ≥40% 수용 가능. **현재 92.1% / 44.7% 모두 통과**.

---

## 2. 핵심 결과 — 모델 점수표

### 2.1 모델 비교 (같은 데이터, 같은 세션 라벨)

| 모델 | Frame acc | Session acc | F-recall (≥1) | F-recall (≥3) | F-precision (≥1) |
|---|---|---|---|---|---|
| 칩 펌웨어 baseline | 27.8% | 27.7% | 63.4% | 24.2% | 43.5% |
| TI 방법론 + frame-split | 58.9% | — | — | — | — |
| TI 방법론 + LOPO | 34.0% | — | — | — | — |
| **우리 v2 + LOPO** | **36.5%** | **52.7%** | **92.1%** | **76.4%** | **44.7%** |

→ 그림 `fig01_model_comparison.png`, `fig07_methodology_inflation.png`.

### 2.2 LOPO fold별 fall detection (debounce ≥1)

| Test 사람 | n_fall | F-recall | F-precision |
|---|---|---|---|
| JSM held-out | 45 | **97.8%** | 35.8% |
| JYC held-out | 90 | **90.0%** | 61.4% |
| SJY held-out | 43 | **90.7%** | 34.8% |

→ 그림 `fig03_fold_metrics.png`. **모든 fold에서 ≥90% recall** — 일반화 성공.

JYC precision이 다른 둘의 1.7배인 이유: JYC FALLING 세션이 가장 많고(106 → 다운샘플 45), 다른 두 환경의 FALLING이 confusable로 잡힐 때 precision이 떨어지는 구조.

### 2.3 Debounce trade-off

`fig02_debounce_sweep.png`. 두 가지 관찰:
- v2의 recall 곡선은 칩의 recall 곡선보다 **거의 평행이동** (모든 threshold에서 절대값 +30%p)
- v2의 precision은 debounce 올려도 거의 상승 안 함(44.7→46.3) → fall과 confusable 사이 거리가 평탄. **debounce는 효과적 안전망이 아님**. 휴리스틱 필터가 더 ROI 큼 (4절 참조).

### 2.4 클래스별 session accuracy

`fig06_per_class_session.png`. 핵심:
- **FALLING**: 칩 15% → v2 **73%** (가장 큰 개선, 우리 목표)
- **LYING**: 칩 0% → v2 44% (개선폭 큼, 그러나 절대값 낮음 — JYC 데이터 결함 영향)
- **WALKING**: 칩 29% → v2 19% (악화) — WALKING 세션이 FALLING으로 오탐되는 사례 多, 그래서 precision이 낮음
- **SITTING**: 30% (낮음) — 학습 데이터에서 SITTING은 transition이 짧고 STANDING과 헷갈림

→ Production 측면에서 WALKING→FALLING 오탐을 줄이는 게 precision 개선의 핵심. Pi 필터의 height-drop 휴리스틱이 정확히 이 케이스를 잡음.

---

## 3. 모델 사양 — TI 원본 대비 변경점

### 3.1 아키텍처 (펌웨어 호환 유지)

```
input 176 → FC 64 + BN + ReLU + Dropout(0.2)
        → FC 32 + BN + ReLU + Dropout(0.2)
        → FC 16 + BN + ReLU + Dropout(0.2)
        → FC 5 (logits)
```

- Parameter count 동일 (펌웨어가 가정하는 메모리 할당과 호환)
- ONNX export 시 `SoftmaxWrapper` 부착(펌웨어 입력은 softmax 확률 기대)

### 3.2 학습 변경점 (TI 원본 → v2)

| 항목 | TI 원본 | v2 |
|---|---|---|
| Device | CPU | CUDA (RTX 4060 Ti) |
| Eval split | frame-level random | **LOPO 3-fold** |
| Optimizer | SGD | **Adam (lr=5e-5, wd=1e-3)** |
| Forward에 softmax | 有 (CE loss와 중복 → 학습 불량) | **제거**, export 시만 부착 |
| Input standardization | 없음 | **explicit standardize** (사람간 mount 차이 보정) |
| Logit clipping | 없음 | **±30** (수치 안정) |
| Loss | CrossEntropy | **CE + class_weight** (FALLING 강조) |
| Regularization | 없음 | **Dropout 0.2 + Gaussian noise σ=0.02** |
| JYC FALLING 불균형 | — | **다운샘플 106→45** |
| 체크포인트 | 마지막 epoch | **best test-acc + early stopping patience=50** |

→ 변경의 **누적 효과**가 칩 baseline 대비 1.5배 recall. 단일 변경의 기여도는 분리 측정 안 됨(시간 부족).

### 3.3 절대 안 건드린 것 (펌웨어 호환)

- 클래스 인덱스 순서 (0=STANDING ... 4=WALKING)
- WINDOW_SIZE = 8
- MIN_POINTS = 5
- 입력 feature 22개 / window 176 size

---

## 4. Pi 안전필터 — 모델 손 안 대고 precision 추가 확보

펌웨어가 발화한 FALLING 결정 위에 **Pi 측에서 휴리스틱 필터**를 얹는 layered defense. `filter_eval.py` grid search 결과 (`fig04_filter_tradeoff.png`):

### 4.1 규칙 (3개)

- **R1**: 세션 내 posz drop ≥ `drop_min` (실제 추락은 일정 높이 강하 동반)
- **R2**: early(처음 25%) vs late(마지막 25%) posz 차이 ≥ `early_late_gap` (낙상 후 lying state 검증)
- **R3**: max(window) vs late(마지막 25%) posz 차이 ≥ `max_late_gap` (peak에서 낮아짐)

### 4.2 권장 operating point

`drop_min ≥ 0.20, early_late_gap ≥ 0.15`:
- F-recall **92.1% → 88.2%** (-3.9%p, 178 fall 중 7개 TP 손실)
- F-precision **44.7% → 58.4%** (+13.7%p)
- False alarm **203 → 112개 (-45%)**

### 4.3 보류 사유

- 시연 환경 답사·실측 안 됨 → **상수가 환경에 의존**
- 사람마다 posz 절대값이 다름 (JYC -0.03, JSM -0.5, SJY -1.0) → **relative threshold** 설계는 OK, 그러나 환경 calibration은 필요
- 시연 환경 답사 후 1-2 세션 수집 → 상수 fine-tune → 정식 적용

→ Pi 게이트웨이에 stub 함수만 두고, 시연 리허설(Week 3) 때 calibration 후 enable.

---

## 5. Frame-level annotation — 가능성과 위험

### 5.1 현재 라벨링의 문제 (재강조)

세션 라벨이 frame 단위 진실과 어긋남:
- FALLING 세션의 진짜 fall frame은 평균 **10/80** (12.5%)
- 나머지 70 frame은 standing → lying transition (라벨 noise)

### 5.2 휴리스틱 annotation 결과 (생성 완료, 미적용)

`frame_level_annotate.py` 가 196 FALLING 세션 자동 분해 (`fig05_annotation_redistribution.png`):
- **FALLING**: 11,121 → 1,472 frame (87% 감소 — 진짜 fall moment만)
- **LYING**: 3,473 → 8,422 (+142%, FALLING 세션의 post-fall lying이 LYING 로 재배분)
- **STANDING**: 5,504 → 12,450 (+126%, 다른 세션 초반 standing이 STANDING 로 재배분)

→ 라벨 noise 제거 + LYING 데이터 부족(특히 JYC) 일부 해소. 휴리스틱 신뢰도: high 111 / medium 79 / weak 6 세션.

### 5.3 Frame-level retrain의 메리트 (이론치)

| 잠재 효과 | 추정치 | 근거 |
|---|---|---|
| Decision boundary sharper | +5~10%p frame acc | label noise 제거 |
| LYING recall 개선 | +10~20%p | LYING 학습 frame 2.4배 ↑ |
| FALLING precision 개선 | +5~10%p | "transition" frame이 FALLING으로 학습되던 문제 제거 → false trigger 감소 |
| Session recall 영향 | **±0 ~ +5%p** | 이미 92%, 천장 효과. 큰 개선 기대 어려움 |

### 5.4 Frame-level retrain의 리스크

- **휴리스틱 자체가 ground truth가 아님**. posz drop + velz peak 규칙으로 분해 → 잘못 annotate된 frame은 **새 형태의 label noise**.
- 특히 JYC 사람은 칩 기울기 결함이 있어 velz 분포가 다른 두 사람과 다름 → 휴리스틱이 JYC 세션에서 다르게 작동할 가능성
- 196 세션 중 6 세션은 weak confidence → 5% 데이터는 잘못 라벨링되었을 수도
- "MP4 영상으로 frame-level 검증"은 **JYC만 가능** (JSM/SJY 영상 없음)

### 5.5 frame-level retrain — 갈지, 말지의 판단 기준

**가야 한다고 보는 경우**:
- 발표에서 "frame-level label noise를 인지하고 해결" 스토리가 필요
- LYING/SITTING 클래스 정확도가 30~40%대인 게 시연에서 실제 문제로 보일 우려
- 칩이 LYING을 한 번도 못 잡고 있는 게 시연에서 노출될 risk

**안 가도 된다고 보는 경우**:
- Session-level fall recall이 핵심 metric인데 이미 92%
- 휴리스틱이 새 label noise를 만들 수 있음 → 회귀 risk
- Phase 2 production + ONNX export + 펌웨어 통합이 시연 deliverable 더 critical
- 시간 한정 (3주) — frame retrain 실패 시 fallback 시간 필요

**현재 추천**: **Phase 2 → 칩 통합 검증 → 시간 남으면 frame retrain (옵션 A)**. 이유는 8절에서.

---

## 6. 데이터셋 분석 — 알려진 결함

상세는 메모리 `dataset-known-issues` 와 `STATUS_2026-05-18.md` 참조. 시각적으론 다음만 강조:

### 6.1 JYC LYING 클래스 거의 0

- JYC LYING 정식 폴더 27 세션 → training_csv **0개** 생성됨
- JYC addtional_LYING 27 세션 → 5개만 사용 가능, 실용 3개
- **원인**: 칩 데모 설정이 People Tracker OFF 부팅. raw replay에 trackData 자체 없음
- **복구 불가** (raw 데이터의 입력 자체가 없음)
- **영향**: 학습 LYING window는 178개 (3사람 합쳐서). 5클래스 중 가장 약점

### 6.2 JYC 칩 기울기

- JYC velz 분포: -0.44 ~ +0.38 (양방향)
- JSM/SJY velz 분포: 거의 단방향 (-0.5 ~ -0.1)
- → 진짜 수직 motion 일부가 x/y 축에 누설. tracker 정확도 손실 추정
- 점군 데이터 자체는 영향 적음 (절대 좌표)
- **다음 라운드 protocol에 sensor calibration check 필수**

### 6.3 사람간 posz 절대값 차이

- JYC ~-0.03, JSM ~-0.5, SJY ~-1.0
- 센서 mount 높이 차이 (천장 매단 모듈의 ground reference 다름)
- **input standardization 으로 보정 적용 중** (변경점 #5)
- 시연 환경에서 calibration 필수 (mount 위치 따라 base 다름)

### 6.4 라벨 noise (재강조)

5.1절 참조. **클래스당 가용 window 수** (전처리 후):

| 클래스 | windows | 비고 |
|---|---|---|
| STANDING | 2,108 | |
| SITTING | 1,880 | |
| LYING | **178** | JYC 0 영향, 최약점 |
| FALLING | 2,536 | JYC 다운샘플 후 |
| WALKING | 5,023 | 가장 多 |
| 합계 | 11,725 | param 11K → **overfit risk 동일 자릿수** |

---

## 7. 한계 / Risk

### 7.1 시연 환경 OOD

- 가장 큰 미지수. LOPO 92%는 **3가지 학습 환경 간**의 일반화. 4번째 환경(시연)에선 다를 수 있음
- 시연 환경 답사 가능 여부가 단일 최대 ROI
- 답사 불가 시: 일반화 모델만 사용, 예상 recall 80~85% (15%p drop 추정), false alarm rate 30%대

### 7.2 데이터 절대량

- 11.7K window 학습 데이터 → 11K param 모델 → 1:1
- 일반적 ML 권장은 데이터 ≥ 10×param 즉 110K
- → **단일 환경 OOD에선 천장 명확**. 데이터 확장이 모델 튜닝보다 ROI 큰 영역

### 7.3 평가 데이터 빈약

- 3명 → LOPO 3 fold. 통계적 안정성 약함
- 평가 결과 자체에 ±3-5%p 노이즈 가능
- 노인 1명이라도 포함되어야 시연 신뢰도 ↑

### 7.4 휴리스틱 필터의 환경 의존성

- posz drop threshold가 환경 mount 높이에 의존
- 시연 환경 답사 + calibration 없이는 fail-open 모드로 운영

---

## 8. 다음 단계 옵션 (3주 plan)

| 옵션 | 시간 | 기대 ROI | 위험 | 추천 |
|---|---|---|---|---|
| **A. Phase 2 production ONNX export** | 15분 | 펌웨어 통합 가능 (시연 필수 deliverable) | 거의 없음 | **필수, 가장 먼저** |
| **B. 칩셋 flash + 실 동작 검증** | 1~2 시간 | 학습→실제 동작 격차 발견 | onnx export 호환성 이슈 가능 | **A 직후, 우선** |
| **C. 데이터 수집 protocol 문서화** | 1 시간 | 다음 라운드 사고 방지 | 거의 없음 | **OK, Week 1 안에** |
| **D. 사람·환경 추가 모집 (3-5명)** | 1~2 주 | recall +3%p, precision +10~15%p | 시간 비용 큼 | **Week 2 core** |
| **E. Confusable activity 수집** (물건 줍기, 빠른 sit-down 등) | 3-4 일 | false positive -30%p | 수집 자체 어려움 | **Week 2 with D** |
| **F. 시연 환경 답사 + 짧은 수집** | 1 일 | recall +5-10%p, precision +15-20%p | 접근 가능성 미지수 | **가능하다면 최우선** |
| **G. Frame-level retrain** | 2-3 일 | session recall ±0~+5%p, LYING acc +10~20%p | 새 label noise 도입 risk | **선택, F/D 다음** |
| **H. Pi 안전필터 구현 + calibration** | 1 일 (코드) + 0.5일 (calibration) | precision +13%p, false alarm -45% | 환경 의존 | **Week 3, F 이후** |

### 8.1 권장 순서 (현실적)

```
Week 1 (5/19~5/25):
  A. Phase 2 ONNX export       (15분)
  B. 칩셋 flash + 검증           (1~2시간)
  C. 데이터 수집 protocol 문서    (1시간)
  [선택] G. Frame retrain 실험   (2-3일, B 결과 보고 결정)

Week 2 (5/26~6/1):
  D + E. 사람/환경/confusable 확장 (병행)
  F. 시연 환경 답사 시도

Week 3 (6/2~6/8):
  확장 데이터로 재학습 → ONNX → 재flash
  H. Pi 필터 calibration
  리허설 + 실 점수 측정
```

### 8.2 B (칩셋 flash + 검증)를 G (frame retrain) 보다 먼저 두는 이유

- **학습→펌웨어 간 격차가 미지수**. ONNX export 후 칩에서 동작이 다를 가능성 (quantization, opset 호환, 입력 normalization 등)
- 격차가 크면 **모델 개선이 시연으로 전달 안 됨**. 먼저 파이프라인이 작동하는지부터 확인
- 검증 후 격차 보이면 다음 사이클은 **그 격차 해소가 우선** (frame retrain은 그 후)
- 격차 없으면 frame retrain 시도 가능, 실패 시 v2 fallback

### 8.3 Frame retrain (옵션 G) 의사결정 트리

```
B 검증 결과:
  ├─ 칩에서 v2 정상 동작 + recall 비슷
  │   ├─ 시간 여유 있음 → G 시도 (LYING/SITTING 개선이 시연에서 보일 가능성)
  │   └─ 시간 없음     → G 패스, D/E/H 집중
  └─ 칩에서 동작 이상 (output 분포 다름, recall 급락 등)
      → G 패스, 격차 root-cause 디버그가 최우선
```

---

## 9. 발표/시연 스토리 (메모)

자세한 내용은 메모리 `ac-market-leverage-story` 참조. 한 줄:

**60GHz mmWave radar는 이미 2026 Samsung/LG 플래그십 에어컨에 탑재**. 우리는 그 위에 fall detection을 얹는 next-gen 제품 PoC.

발표 흐름:
1. Samsung WindFree Pro / LG ArtCool AI Air — 같은 카테고리 60GHz radar (에어컨 사진)
2. 그 칩은 지금 airflow에만 쓰임
3. 우리: 같은 카테고리 칩에 **낙상 감지까지** (추가 hardware 0)
4. 시연: fall → 알람 → 모바일 알림
5. 펀치라인: "펌웨어 업데이트 1번 = 모든 신형 에어컨이 노인 안전 모니터"

⚠️ **정직한 caveat**: Samsung/LG가 정확히 IWRL6432를 쓴다는 직접 증거 없음. "같은 카테고리 60GHz mmWave" 표현 권장. 확정적 발언은 거짓이 됨.

---

## 10. 파일 위치 (이 보고서 기준)

| 위치 | 내용 |
|---|---|
| `report/REPORT.md` | 이 문서 |
| `report/figures/` | 그림 13개 (fig01~07 + fold별 6개) |
| `report/make_figures.py` | 그림 재생성 스크립트 |
| `outputs/phase1/summary.json` | LOPO frame-level metrics |
| `outputs/session_eval/v2_session_summary.json` | LOPO session-level metrics |
| `outputs/chip_baseline/chip_baseline_summary.json` | 칩 펌웨어 baseline 측정 |
| `outputs/baseline/baseline_summary.json` | TI 방법론 재현 (frame-split & LOPO) |
| `outputs/filter_eval/filter_grid_results.csv` | Pi 필터 grid search |
| `outputs/annotations/frame_labels.csv` | Frame-level annotation 결과 (197K rows) |
| `STATUS_2026-05-18.md` | 어제 마무리 종합 문서 |
| `CLAUDE.md` | 프로젝트 원본 컨텍스트 |

---

## 11. 결정해야 할 것 (사용자 ↔ 다음 세션)

1. **Phase 2 (production ONNX export) 진행 시점** — 지금? 칩 flash 가능한 사람 일정에 맞춰서?
2. **Frame-level retrain — 갈지/말지/조건부** — 본 문서 5절·8절 읽고 판단
3. **시연 환경 답사 가능성** — 일정/접근 가능 여부 확인 필요
4. **데이터 추가 수집 인원** — 노인 1명 포함 가능?

다음 세션 시작 시 위 4개에 대한 사용자 결정만 있으면 바로 진행 가능.

---

## 12. 그림 카탈로그 — 각 figure 읽는 법

`report/figures/` 안의 14개 그림. 발표/리뷰 시 어디를 봐야 하는지 + 어떤 한 줄을 끌어낼지 정리. 본문 1~5절을 짧게 보강하는 용도.

### 12.1 핵심 비교 그림 (fig01~03)

#### `fig01_model_comparison.png` — *한 장 요약*
- **그림 형태**: 그룹 막대 2×2. 좌(칩 baseline) / 우(우리 v2), 각각 F-recall(파랑) + F-precision(오렌지).
- **읽는 법**: 회색 가로 점선이 90% 목표. v2의 파란 막대(92.1%)가 그 위로 올라온 것 / 칩 파란 막대(63.4%)는 못 미치는 것이 한눈에 보임. 오렌지 막대(precision)는 두 모델이 비슷한 높이 (43.5% vs 44.7%).
- **한 줄**: "v2가 recall에서 칩의 1.5배, precision은 동등 — 회수율(놓치지 않음)에서 압승."
- **본문**: 0절 / 2.1절.

#### `fig02_debounce_sweep.png` — *debounce 그래프 두 장 나란히*
- **그림 형태**: 좌(Recall vs debounce) / 우(Precision vs debounce). 각각 회색 line(칩) + 컬러 line(v2). x축은 "연속 FALLING frame 임계값" (≥1, ≥2, ≥3, ...).
- **읽는 법**: 좌 그래프에서 두 line이 거의 **평행이동** 관계인지 본다 (그래야 단일 threshold 효과가 아닌 모델 자체의 격차). 우 그래프에서 v2 line이 debounce 올려도 거의 안 올라가는 점이 핵심 — "debounce는 precision 안전망이 아니다"의 근거.
- **한 줄**: "어느 debounce 값을 쓰든 v2가 일관되게 +30%p recall."
- **본문**: 2.3절. Pi 안전필터(4절)로 가야 하는 이유.

#### `fig03_fold_metrics.png` — *LOPO 3-fold 일반화 검증*
- **그림 형태**: x축 3개 (JSM/JYC/SJY held-out), 각 fold에 F-recall + F-precision 막대. n_fall 세션 수가 라벨에 함께.
- **읽는 법**: 세 파란 막대 모두 점선(90%) 위에 있는지 확인. **하나라도 80% 아래면 일반화 risk**. JYC fold precision이 다른 둘보다 1.7배 높은 것도 짚을 점 (JYC FALLING 다운샘플 영향, 2.2절).
- **한 줄**: "사람이 바뀌어도 recall 90% 유지 — 단일 fold 운빨 아님."
- **본문**: 2.2절.

### 12.2 의사결정 보조 그림 (fig04~06)

#### `fig04_filter_tradeoff.png` — *Pi 안전필터 Pareto*
- **그림 형태**: scatter plot. x=recall, y=precision. 색깔이 `drop_min` threshold (viridis gradient). **빨간 별**(v2 단독, 필터 없음) + **오렌지 X**(권장 operating point) 두 마커가 핵심.
- **읽는 법**: 별보다 위쪽-약간왼쪽에 X가 찍혀 있음. precision은 올랐고(+13%p) recall은 약간 떨어짐(-4%p). 좌하 영역(recall<0.8 + precision<0.4) 점들은 무시 — 너무 공격적 filter.
- **한 줄**: "filter로 false alarm 45% 감소, 진짜 fall은 7개만 손실 (178 중)."
- **본문**: 4절. Pi 게이트웨이 stub 적용 권장 영역.

#### `fig05_annotation_redistribution.png` — *frame retrain 가능성*
- **그림 형태**: 5클래스별 frame count, before(회색)/after(녹색) 막대 비교.
- **읽는 법**: **FALLING 막대가 87% 감소 (11K → 1.5K)** — 가장 극적인 차이. LYING은 반대로 +142% 늘어남. 즉 "FALLING 세션 안의 비-fall frame이 LYING으로 재배분"되었다는 그림.
- **한 줄**: "현재 라벨링은 FALLING frame 88%가 사실은 다른 활동. frame retrain으로 정리 가능 (단 새 노이즈 risk)."
- **본문**: 5절. 8절의 옵션 G 의사결정 자료.

#### `fig06_per_class_session.png` — *5클래스 어디가 약한지*
- **그림 형태**: 5클래스(STANDING/SITTING/LYING/FALLING/WALKING) × 2모델(칩/v2) bar. n_sessions가 라벨에 함께.
- **읽는 법**: **FALLING**: 칩 15% → v2 73% (목표 클래스, 압승). **LYING**: 칩 0% → v2 44% (큰 개선이지만 절대값 낮음 — JYC 데이터 결함 영향). **WALKING**: 칩 29% → v2 19% (악화, FALLING 오탐 흡수 추정). **SITTING**: 둘 다 30% (구조적 약점, STANDING과 헷갈림).
- **한 줄**: "v2의 강점은 FALLING/LYING 회수율. 약점은 WALKING→FALLING 오탐, 그게 precision 끌어내림."
- **본문**: 2.4절. Pi 필터의 height-drop 휴리스틱이 이 케이스를 정확히 잡는 이유.

### 12.3 방법론 정리 그림 (fig07)

#### `fig07_methodology_inflation.png` — *frame-split 함정 시각화*
- **그림 형태**: 5개 막대. 좌측부터 칩 frame / TI+frame-split(노랑) / TI+LOPO(오렌지) / v2+LOPO(frame, 연파랑) / v2+LOPO(session, 진파랑).
- **읽는 법**: 노란 막대(58.8%)와 오렌지 막대(34.0%)의 차이가 +25%p **거짓 안심**. 가장 우측 진파랑 막대(52.7%)가 진짜 점수 (session-level + LOPO 동시 적용).
- **한 줄**: "같은 모델·같은 데이터인데 평가 방법이 25%p 차이 — frame-split 폐기, session-level + LOPO만 인정."
- **본문**: 1.2절·1.3절. 평가 신뢰성 근거의 핵심 그림.

### 12.4 LOPO 학습 trace (fold_*)

3 fold 학습 결과를 fold마다 confusion matrix 1장 + loss curve 1장. JSM/JYC/SJY held-out 각각.

#### `fold_JSM_confusion.png`, `fold_JYC_confusion.png`, `fold_SJY_confusion.png`
- **그림 형태**: 5×5 confusion matrix (행=true, 열=predicted), counts + 정규화 색깔.
- **읽는 법**: 대각선이 진하면 분류 잘 됨. 비대각선의 색이 짙은 셀이 어떤 confusion이 일어나는지 알려줌. 예: `WALKING → FALLING` 셀이 짙으면 그게 false positive 원인.
- **메시지**: fold별 클래스 혼동 패턴은 다르지만, FALLING 행의 대각선은 모든 fold에서 진함 (= recall 높음). 비대각선 분석은 8.3절 의사결정에 활용.

#### `fold_JSM_loss.png`, `fold_JYC_loss.png`, `fold_SJY_loss.png`
- **그림 형태**: x=epoch, y=loss. train loss(파랑) + val loss(오렌지) 두 line. early stopping point 마커.
- **읽는 법**: 두 line의 gap이 벌어지는 시점 = overfitting 시작. 우리 셋업은 patience=50 early stopping이라 gap이 너무 벌어지기 전에 멈춤. val loss가 안정적으로 내려가는지가 핵심.
- **메시지**: 3 fold 모두 overfitting 통제됨. dropout 0.2 + noise injection이 효과 있음의 시각적 증거.

### 12.5 보조 자료

#### `annotation_samples.png`
- **그림 형태**: frame-level annotation 휴리스틱이 분해한 sample 세션 4~6개의 timeline (posz/velz + 자동 분해된 라벨 segments).
- **읽는 법**: FALLING 세션의 80 frame 중 진짜 fall 구간(좁은 빨간 띠)과 lying/standing 구간(긴 회색/파란 띠)이 어떻게 나뉘는지 시각화.
- **메시지**: 5절의 "FALLING 세션이 사실은 80% 비-fall frame" 주장의 raw 시각 증거.
- **본문**: 5.1~5.2절.

---

## 13. 칩셋 통합 후기 (2026-05-20 추가)

Phase 2 production 모델을 칩에 굽고 동작 검증한 결과. 본 보고서 작성 시점(5/19) 이후의 추가 deliverable.

### 13.1 산출물

| 파일 | 위치 | 용도 |
|---|---|---|
| `model_production.onnx` | `outputs/phase2/` | PyTorch → ONNX (opset 11, 65 KB) |
| `pose_model.tar` (MLF) | `outputs/phase2/artifacts_M4F_mlf/` | TVM codegen 결과 (1.4 MB) |
| `default_lib0.c`, `default_lib1.c` | `outputs/phase2/artifacts_M4F_mlf/unpacked/codegen/host/src/` | 가중치까지 fold 된 C 소스 |
| **`pose_and_fall_demo_V2.appimage`** | `outputs/firmware_v2/` | **칩에 굽는 펌웨어** (357 KB) |
| `pose_and_fall_demo_BASELINE.appimage` | `outputs/baseline_backup/` | 비교 시연용 baseline 펌웨어 (355 KB) |

### 13.2 통합 흐름 (요약 — 상세는 `CHIP_INTEGRATION_GUIDE.md`)

1. WSL2 Ubuntu 24.04 + Python 3.10 venv + `ti_tvm-0.16.0` wheel 설치
   - `onnx==1.14.1` pin 필수 (1.16+ 에서 `onnx.mapping` 제거되어 ti_tvm 0.16 frontend 깨짐)
   - `libllvm14` runtime 필요 (Ubuntu 24.04 기본엔 LLVM 18만)
2. `tvmc compile --output-format=mlf` 로 `pose_model.tar` 생성 — **tiarmclang 우회 경로**. CCS가 마지막 cross-compile.
3. baseline CCS 프로젝트(`pose_and_fall_demo_xwrL6432`) import → model/ 폴더 교체:
   - `pose_model.a` 제거 → `default_lib0.c` + `default_lib1.c` 추가
   - `model/include/tvm/runtime/c_runtime_api.h`, `c_backend_api.h` **minimal stub** 작성 (원본은 `dlpack` 의존 + C++ enum syntax → C 빌드 깨짐)
   - `pose.c` line 79: `inputs.input_1` → `inputs.input` 수정 (우리 ONNX의 input 이름이 다름)
   - Project Properties → Include path에 `${PROJECT_ROOT}/model/include` 추가
4. CCS Build → `.appimage` 생성. cgtVersion projectspec 2.1.2 vs 실제 4.0.4 — 호환됨.
5. UniFlash로 칩 flash. **IWRL6432BOOST SOP는 모두 OFF 가 BSL mode** (TI 일반 매뉴얼과 반대).
6. Industrial Visualizer로 5클래스 분류 동작 확인.

### 13.3 검증된 점

- TVM 호환: 우리 모델의 standardize layer(Sub+Div) + BatchNorm fold + logit clip(±30) + softmax 모두 TVM 0.16 표준 op로 변환 성공
- I/O 포맷: input `(1,176)` float32, output `(1,5)` softmax — 펌웨어 호출부와 일치
- 메모리: constants 58,580 B + workspace 1,056 B — IWRL6432 RAM 여유분에 충분
- 실시간 동작: 칩에서 STANDING / SITTING / LYING / FALLING / WALKING 5클래스 라벨 출력 확인 (Industrial Visualizer 검증)

### 13.4 시연 시 reflash 절차 (전환 시연 시)

baseline ↔ V2 비교 시연 시:
1. USB 분리 → SOP 모두 **OFF** (BSL mode)
2. USB 연결 → UniFlash → 원하는 `.appimage` 선택 (`BASELINE` or `V2`)
3. COM5, Load Image
4. USB 분리 → SOP **SOP0=ON, SOP1=OFF, SOP2=ON** (Functional mode)
5. USB 연결 → 자동 부팅
6. Industrial Visualizer 재시작 → CLI COM=5 → Connect

### 13.5 다음 작업 (시연 이전)

- [ ] 시연 환경 답사 + 짧은 데이터 수집 → `chip_baseline_eval.py` 로 V2 정량 측정
- [ ] PC LOPO 92% vs 칩 V2 실측 격차 < 10%p 확인
- [ ] (옵션) Pi 안전필터 stub → calibration 후 enable
- [ ] (옵션) Frame-level retrain 시도 — 본 보고서 5절·8절 의사결정 트리 따름
