# shark-model — WE-Meet 낙상 감지 모델

TI **IWRL6432** 60GHz mmWave 레이더 기반 5-class 자세/낙상 분류 모델의 학습·평가·내보내기(ONNX) 파이프라인.
백엔드(`shark-baroalert`)는 `FALLING` 예측을 받아 FCM 알림을 트리거한다.

이 저장소는 **모델 작업물**(학습 코드 + 배포 모델 + 분석 리포트)만 담는다.
원시 데이터셋·사전학습 가중치·검증용 일회성 스크립트는 제외(아래 [데이터셋](#데이터셋) 참조).

---

## 폴더 구조

```
shark-model/
├── README.md
├── requirements.txt
├── data_manifest.csv          # 학습 세션 메타데이터 (filepath·class·person). 데이터 본체는 미포함
├── src/                       # 학습/내보내기 파이프라인
│   ├── train.py               # Phase 1 LOPO 3-fold CV + Phase 2 production 학습 + ONNX export
│   ├── frame_level_annotate.py  # frame-level 휴리스틱 라벨러 (train.py가 import)
│   └── export_onnx.py         # 저장된 .pth → ONNX 재변환 + 검증
├── notebooks/
│   └── pose_and_fall_model_training.ipynb   # TI 원본 학습 노트북
├── modules/
│   └── helper_functions.py    # 노트북용 TI 헬퍼 (노트북은 repo 루트에서 실행)
├── models/
│   └── jyc2_demo/             # 배포 모델 (시연용)
│       ├── model_production.pth
│       ├── model_production.onnx       # 펌웨어 빌드 입력
│       ├── onnx_verification.txt       # PyTorch↔ONNX 일치 검증
│       ├── in_dist_val_metrics.json
│       └── loss_curve.png
├── docs/
│   └── CHIP_INTEGRATION_GUIDE.md   # tvmc 컴파일 → CCS 빌드 → flash 가이드
└── report/
    ├── REPORT.md              # 의사결정·실험 종합 리포트
    └── figures/              # 리포트 그림 14종
```

---

## 클래스 인덱스 매핑 (고정 — 변경 금지)

펌웨어 `ML_Attrs` / 백엔드 schema / 학습 코드가 모두 이 순서에 정합한다.

| index | 학습 라벨 | 펌웨어 라벨 | 비고 |
|:-----:|:---------|:-----------|:-----|
| 0 | STANDING | Stood   | |
| 1 | SITTING  | Sat     | |
| 2 | LYING    | Lying   | |
| 3 | FALLING  | Falling | ← 백엔드 FCM 트리거 |
| 4 | WALKING  | Walking | |

---

## 모델 카드 — `models/jyc2_demo`

| 항목 | 값 |
|:-----|:---|
| 아키텍처 | 4-layer FC: **176 → 64 → 32 → 16 → 5** (BatchNorm + Linear + ReLU) |
| 입력 | `(1, 176)` = 22 feature × 8 frame |
| 출력 | `(1, 5)` softmax 확률 |
| Feature (22) | posz · vel(x,y,z) · acc(x,y,z) · 상위 5포인트의 (y,z,snr) |
| Window | 8-frame sliding (펌웨어 `NUM_FRAMES_OF_DATA=8`) |
| Min points | 5 (펌웨어 `ML_TYPE3_FEATURE_MIN_COUNT=5`) |
| ONNX | opset 11, PyTorch↔ONNX max abs diff `1.5e-10` (검증 통과) |

**성능 (in-distribution holdout, random 10% 세션):**

| 지표 | 값 |
|:-----|:---|
| Overall accuracy | 59.5% |
| Falling recall | 50.0% |
| Falling precision | 32.7% |

> ⚠️ 위 수치는 학습 데이터와 같은 분포에서 측정한 **낙관적 상한**이다.
> 새 환경(OOD)에서의 일반화 성능과 한계(모델이 트래커 posz 레벨 위주로 학습되어
> 낙하 '속도'를 잘 못 봄)는 [`report/REPORT.md`](report/REPORT.md)의 LOPO 분석 참조.

---

## 사용법

```bash
pip install -r requirements.txt   # torch는 CUDA 빌드 권장 (requirements.txt 주석 참조)

# 재학습 (데이터셋 필요 — 아래 데이터셋 절 참조)
python src/train.py --phase all   # Phase 1(LOPO CV) + Phase 2(production)
python src/train.py --phase 1     # 평가만
python src/train.py --phase 2     # production 학습만
python src/train.py --smoke       # epochs=20, 파이프라인 sanity check

# 저장된 .pth → ONNX 재변환 + 검증
python src/export_onnx.py
```

학습 산출물(`outputs/`, `*.pkl`, `*.log`)은 `.gitignore` 처리되어 커밋되지 않는다.

---

## 데이터셋

원시 데이터셋은 **용량(2.6GB) 및 사적 영상 보호**를 위해 저장소에서 제외한다.
[`data_manifest.csv`](data_manifest.csv)에 전체 세션 목록(경로·클래스·수집자)이 기록돼 있다.

기대 구조 (3 환경 × 3명 = 9그룹, 클래스당 폴더명이 곧 라벨):

```
2026dataset_1차/
└── {JSM,JYC,SJY}_dataset/
    └── {FALLING,LYING,SITTING,STANDING,WALKING}/
        └── .../replay_*_training.csv
```

`train.py`는 `data_manifest.csv`의 절대 경로를 따라 데이터를 읽는다.
다른 머신에서 재학습하려면 manifest의 경로를 로컬 데이터 위치로 갱신할 것.

---

## 펌웨어 호환 제약 (변경 시 펌웨어 재빌드 영향)

- 모델 아키텍처 `176→64→32→16→5` 고정 (펌웨어가 이 구조로 메모리 할당)
- `WINDOW_SIZE = 8`, `MIN_POINTS = 5` 고정
- 클래스 인덱스/이름 매핑 고정

펌웨어 배포 절차(tvmc compile → CCS 빌드 → flash)는 [`docs/CHIP_INTEGRATION_GUIDE.md`](docs/CHIP_INTEGRATION_GUIDE.md) 참조.
