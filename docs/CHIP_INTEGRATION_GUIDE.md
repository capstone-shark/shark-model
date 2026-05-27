# 칩 통합 가이드 — Phase 2 산출물 → IWRL6432 동작 검증

작성일: 2026-05-20 · 시연: 2026-06-08 · 작업 디렉토리 `C:\2026caps-train`

> 이 문서는 **`outputs/phase2/model_production.onnx`** 를 TI IWRL6432BOOST 칩에 올려서 동작시키기 위한 step-by-step 가이드. ALPSALPINE 셋업 PDF + TI radar_toolbox user guide + Edge AI Studio guide 종합.

---

## 0. 한 줄 요약

```
.onnx (PC, 완료)
  → ti_tvm compile (WSL2/Linux, Python 3.10) → pose_model.a + tvmgen_default.h
  → CCS 프로젝트 import + model 폴더 파일 교체 → 빌드 → .out / .appimage
  → uniflash → 칩 flash
  → Industrial Visualizer / Pi 에서 동작 확인
```

**예상 소요 시간**:
- 의존성 셋업 (CCS + WSL + ti_tvm + tiarmclang): **1.5~3시간** (처음 셋업 시)
- ONNX → .a → 빌드 → flash → 검증: **1~2시간**
- 합계: **3~5시간**

---

## 1. 사전 환경 체크리스트

### 1.1 이미 갖춘 것 (확인됨)
- [x] HW: Raspberry Pi + IWRL6432BOOST + USB
- [x] UNI Flash 9.5.0
- [x] MMWAVE-L-SDK 05.05.04.02
- [x] Radar Toolbox 4.00.00.05 (TVM wheel + 4-CCS-Integration 예제 포함)
- [x] **Pi에 VS Code SSH 원격 환경** — 실측 데이터 수집용
- [x] `tools/mmwave_data_recorder/src/gui_lite.py` + `points_and_tracks_annotate.py` — 데이터 로깅/주석 도구

### 1.2 추가 설치 필요
- [ ] **CCSTUDIO 20.5.0** (Windows installer, ~2GB)
- [ ] **Python 3.10.11** (TI ti_tvm wheel이 cp310 이라 다른 버전 불가)
- [ ] **WSL2 + Ubuntu 22.04** (ti_tvm wheel이 linux_x86_64 라 Linux 환경 필수)
- [ ] **TI ARM-CGT-CLANG 2.1.2+** (tiarmclang 컴파일러)
- [ ] **TI Neural Network Compiler (NNC)** — radar_toolbox 안에 wheel 이미 포함

### 1.3 우리 산출물 (이미 생성)
- `outputs/phase2/model_production.onnx` — 입력 `(1, 176)`, 출력 `(1, 5)` softmax 확률
- 클래스 인덱스: `0=STANDING, 1=SITTING, 2=LYING, 3=FALLING, 4=WALKING`

---

## 2. 의존성 설치 (Step 0)

### 2.1 CCSTUDIO 20.5.0
1. https://www.ti.com/tool/ko-kr/CCSTUDIO 에서 Windows 인스톨러 다운로드
2. 설치 시 **"SimpleLink mmWave Sensors"** 컴포넌트 선택 (M4F 지원)
3. 설치 경로 기본값 `C:\ti\ccs1250\` 유지 권장

### 2.2 TI ARM-CGT-CLANG
- CCS 인스톨러에 포함되어 있을 가능성 큼. 별도 필요 시 TI 사이트에서 ARM-CGT-CLANG 2.1.2+ 다운로드
- 설치 후 `tiarmclang` 명령 (또는 절대 경로) 이 호출 가능해야 함
- 위치 예: `C:\ti\ccs1250\ccs\tools\compiler\ti-cgt-armllvm_*` 또는 `~/ti/ti-cgt-armllvm_*/bin/tiarmclang`

### 2.3 WSL2 + Ubuntu (Windows 사용자 필수)
ti_tvm wheel 이 Linux 전용이라 WSL2 필요.

```powershell
# PowerShell 관리자 모드
wsl --install -d Ubuntu-22.04
# 재부팅 후 Ubuntu 계정 생성
```

설치 후 WSL 안에서:
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3.10 python3.10-venv python3-pip build-essential
```

### 2.4 Python 3.10 venv + ti_tvm 설치 (WSL 안)

```bash
# WSL 안에서, /mnt/c/ti/ 로 Windows 측 TI 폴더 접근 가능
mkdir -p ~/ti_tvm_env && cd ~/ti_tvm_env
python3.10 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install /mnt/c/ti/radar_toolbox_4_00_00_05/tools/machine_learning_flow/Jupyter_Notebook/src/3-TVM_codegen/ti_tvm-0.16.0-cp310-cp310-linux_x86_64.whl

# 검증
tvmc --version
which tvmc
```

`tvmc --version` 이 정상 출력되면 OK. 실패하면 보통 의존성 부족 → 에러 메시지 보고 pip install 보완.

### 2.5 tiarmclang을 WSL에서 호출 가능하게
가장 간단한 방법: tiarmclang 의 Linux 버전을 별도 설치 (TI 사이트에서 Linux 패키지)
또는 Windows 측 tiarmclang.exe 를 `/mnt/c/ti/.../tiarmclang.exe` 경로로 직접 호출 (PATH 추가)

> ⚠️ **여기가 가장 막힐 수 있는 포인트**. tvmc compile 의 `--cross-compiler=tiarmclang` 옵션이 WSL 환경에서 동작해야 함. 안 되면 trouble-shoot section 9.1 참조.

---

## 3. ONNX → pose_model.a 변환 (Step 1)

WSL 안에서 venv 활성화 후:

```bash
cd ~/ti_tvm_env
source venv/bin/activate

# 우리 산출물 위치 (Windows 측을 mount로 접근)
ONNX=/mnt/c/2026caps-train/outputs/phase2/model_production.onnx
OUT_DIR=/mnt/c/2026caps-train/outputs/phase2/artifacts_M4F_soft_Linear
mkdir -p $OUT_DIR

export TVMC_OPTIONS="--target-c-device=cortex-m4 --runtime=crt --executor=aot --executor-aot-interface-api=c --executor-aot-unpacked-api=1 --pass-config tir.disable_vectorize=1 --pass-config tir.usmp.algorithm=hill_climb --output-format=a"
export TIARMCLANG_OPTIONS="-Os -mcpu=cortex-m4 -march=armv7e-m -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16"

tvmc compile $TVMC_OPTIONS --verbose --target="c" $ONNX -o $OUT_DIR/pose_model.a --cross-compiler="tiarmclang" --cross-compiler-options="$TIARMCLANG_OPTIONS"
```

성공 시 `$OUT_DIR/pose_model.a` + `$OUT_DIR/tvmgen_default.h` 생성.

> 💡 **우리 v2 모델 특이사항** (TI 노트북 대비 다른 점, 호환성 영향):
> - **Input standardization layer** 가 graph 내부에 있음 (Sub + Div). TVM이 잘 처리 — 다만 칩측 펌웨어가 raw 22-feature를 그대로 모델에 넘겨야 함 (double-normalize 금지)
> - **BatchNorm + Logit clipping (Clamp)** 도 graph 내부. TVM 0.16 표준 op 라 OK
> - **Softmax 출력** — 기존 TI 모델도 softmax 출력이라 펌웨어 `pose.c` 의 `tvmgen_default_run` 호출부 변경 불필요

---

## 4. CCS 프로젝트 import + 모델 교체 (Step 2)

### 4.1 CCS 워크스페이스 생성 + 프로젝트 import
1. CCS 실행 → workspace 선택 (예: `C:\Users\user\workspace_pose`)
2. **File → Import → CCS Projects**
3. Browse → `C:\ti\radar_toolbox_4_00_00_05\source\ti\examples\Industrial_and_Personal_Electronics\Pose_And_Fall_Detection\src\xWRL6432\`
4. `pose_and_fall_demo_xwrL6432` 체크 → **Copy projects into workspace** 체크 → Finish

### 4.2 model 폴더 파일 교체
CCS 프로젝트 Explorer 에서 `pose_and_fall_demo_xwrL6432/model/` 폴더:

```
기존:  pose_model.a, tvmgen_default.h    (TI baseline 모델)
대체:  우리 산출물로 덮어쓰기
```

PowerShell에서:
```powershell
$workspace = "C:\Users\user\workspace_pose\pose_and_fall_demo_xwrL6432\model"
$src = "C:\2026caps-train\outputs\phase2\artifacts_M4F_soft_Linear"

Copy-Item "$src\pose_model.a" "$workspace\pose_model.a" -Force
Copy-Item "$src\tvmgen_default.h" "$workspace\tvmgen_default.h" -Force
```

### 4.3 (선택) 클래스 라벨 매핑 확인
`pose.h` 또는 `pose.c` 에 클래스 enum 정의가 있다면 우리 매핑과 일치 확인:
```
enum: STANDING=0, SITTING=1, LYING=2, FALLING=3, WALKING=4
```
일치 안 하면 펌웨어 결정 로직이 잘못된 라벨 사용. CLAUDE.md 명시 — 매핑 안 바꿈.

---

## 5. CCS 빌드 (Step 3)

1. CCS Project Explorer → 프로젝트 우클릭 → **Build Project**
2. 성공 시 `Debug/` 폴더에 `.out` 파일 생성
3. Boot image generation: 프로젝트 폴더의 `makefile_ccs_bootimage_gen` 실행 → `.appimage`

빌드 실패 시 흔한 원인:
- include path 의 `tvmgen_default.h` 충돌 → pre-build clean 후 재빌드
- 라이브러리 link 경로 — `model/pose_model.a` 가 link list에 들어있어야 함 (projectspec 기본값에 있음)

---

## 6. 칩 Flash (Step 4)

1. IWRL6432BOOST 의 SOP 점퍼를 **flash mode** 로 설정 (보드 매뉴얼 참조, 보통 SOP0=1, SOP1=0, SOP2=0)
2. USB 연결 → COM 포트 확인 (장치관리자)
3. UNI Flash 실행 → New Configuration → Device `IWRL6432`
4. Flash image: 5절에서 생성된 `.appimage` 선택
5. Load Image → 완료 후 SOP를 **functional mode** 로 변경 → 보드 재부팅

---

## 7. 동작 검증 (Step 5) — **이게 진짜 reality check**

### 7.1 Industrial Visualizer (실시간 시각화)
```
C:\ti\radar_toolbox_4_00_00_05\tools\visualizers\Applications_Visualizer\Industrial_Visualizer
```
1. `pip install -r requirements.txt` 후 GUI 실행
2. Device = `xWRL6432`, Demo = `Point Cloud Classification`
3. CLI COM 포트 입력 → Connect → **Save Data to File** 체크
4. Configuration: TI 가 제공하는 mmw config 파일 선택
5. Start and Send Configuration → 실시간 ML 결과 출력 확인

✅ **첫 검증 포인트**: 사람이 서 있을 때 STANDING, 걸을 때 WALKING 으로 분류되는가?
✅ **두번째**: 일부러 누우면 LYING / 빠르게 쓰러지면 FALLING 으로 잡히는가?

### 7.2 raw replay CSV 수집 → 정량 평가
```powershell
cd C:\ti\radar_toolbox_4_00_00_05\tools\mmwave_data_recorder\src
python gui_lite.py  # setting.txt 의 COM 포트 등 미리 확인
```
- 시연 환경에서 1~2명 × 각 클래스 1-2 세션 수집 (총 10~20 세션 권장)
- 출력: `replay_*.csv` (기존 학습 데이터 포맷과 동일)

### 7.3 chip_baseline_eval.py 로 측정
```powershell
cd C:\2026caps-train
# chip_baseline_eval.py 의 데이터 경로를 새 수집 폴더로 임시 수정 후 실행
python chip_baseline_eval.py
```

기대 결과 비교:
- **PC v2 LOPO**: F-recall 92.1%
- **새 칩 펌웨어 (우리 모델)**: ?
- **차이 < 10%p** 면 통합 성공. 차이 > 10%p 면 격차 디버그 필요 (8절).

### 7.4 (시연용 최소 검증) Pi 헤드리스
사용자의 평소 워크플로 — Pi 에서 칩 USB 연결 후 raw 시계열 받기 — 가 이미 정착돼 있으므로 CSV 수집 후 SCP / SMB 로 PC 로 복사 → chip_baseline_eval 실행이 가장 빠른 경로.

---

## 8. 격차 디버그 (PC vs 칩 출력 다르면)

### 8.1 우선 의심 #1 — Input standardization double-normalize
- **증상**: 칩 출력 분포가 거의 한 클래스에 치우침 (예: 거의 다 STANDING)
- **원인**: 우리 v2 모델 graph 내부에 `(x - mean) / std` layer 포함. 펌웨어가 raw input을 또 normalize 하면 double 적용
- **해결**: `pose.c` 의 모델 호출 직전 코드 검토. 만약 별도 normalize 가 있다면 제거. 또는 우리 모델 측에서 standardize layer 빼고 재 export.

### 8.2 우선 의심 #2 — Input feature 순서
- TI 표준 feature: `posz, velx, vely, velz, accx, accy, accz, y0, z0, snr0, ..., y4, z4, snr4` (22차원 × 8 window = 176)
- 우리 train.py 의 build_xy 가 같은 순서 따르는지 확인 (`train.py` 의 `FEATURES` 또는 preprocess 함수)
- 다르면 칩에서 잘못된 feature 가 모델에 들어감 → 출력 garbage

### 8.3 우선 의심 #3 — Softmax 중복
- 칩의 ML decision logic 이 softmax 출력을 받았을 때, 우리도 softmax 출력. 영향: argmax 결정엔 무관. 단 확률값 자체를 사용하는 로직 (예: confidence threshold) 이 있으면 sharper 분포 → threshold 조정 필요할 수 있음.

### 8.4 디버그 도구
```bash
# WSL 안: 같은 input으로 PC ONNX inference
cd /mnt/c/2026caps-train
source ~/ti_tvm_env/venv/bin/activate
python -c "
import onnxruntime as ort
import numpy as np
sess = ort.InferenceSession('outputs/phase2/model_production.onnx')
# 칩에서 같은 input 1개를 hex 출력으로 받아서 비교
x = np.zeros((1,176), dtype=np.float32)  # 실제 칩 input으로 교체
print(sess.run(None, {'input': x})[0])
"
```

PC 출력 vs 칩 ML 출력 (frameData_mlResult) 비교 → 어디서 다른지 분리.

---

## 9. Trouble-shoot 모음

### 9.1 tvmc compile 단계에서 tiarmclang not found
- WSL에서 Windows 측 tiarmclang.exe 직접 호출은 어렵 (Linux ELF vs Windows PE 다름)
- 해결: tiarmclang 의 Linux 패키지를 별도 다운로드 후 WSL 에 설치
- 또는 빠른 우회: **CCS 통합 빌드** 단계에서 cross compile (tvmc는 그래프 생성, CCS 가 마지막 컴파일)
  - 이 경우 `tvmc compile --output-format=mlf` 로 .tar 받고 풀어서 CCS에 통째로 import

### 9.2 ONNX opset 호환 안 됨
- 우리 export 시 opset=11 사용. ti_tvm 0.16 은 opset 11~13 지원 (보통)
- 안 되면 train.py `torch.onnx.export` 의 opset_version 을 13으로 올려서 재 export

### 9.3 CCS 빌드 시 BatchNorm 미지원 에러
- TVM 컴파일이 BN을 graph에 fold 못한 경우 (드물지만 발생)
- 해결: PyTorch 측에서 `torch.onnx.export` 전에 `model.eval()` + BatchNorm을 affine으로 fuse
- 우리 `export_onnx.py` 의 `model.eval()` 호출은 이미 적용 → 보통 문제 없음

### 9.4 칩 부팅 안 됨 (LED 안 켜짐)
- SOP 점퍼 functional mode 확인
- USB 전원 부족 — 별도 5V 어댑터 사용
- 펌웨어 link 단계에서 메모리 초과 → `linker.cmd` 의 .text 섹션 크기 확인. 우리 모델은 TI baseline 과 같은 param count 라 보통 OK.

---

## 10. 빠른 cheatsheet (이미 셋업 끝난 가정)

```bash
# WSL 에서:
source ~/ti_tvm_env/venv/bin/activate
cd ~/ti_tvm_env

export TVMC_OPTIONS="--target-c-device=cortex-m4 --runtime=crt --executor=aot --executor-aot-interface-api=c --executor-aot-unpacked-api=1 --pass-config tir.disable_vectorize=1 --pass-config tir.usmp.algorithm=hill_climb --output-format=a"
export TIARMCLANG_OPTIONS="-Os -mcpu=cortex-m4 -march=armv7e-m -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16"

tvmc compile $TVMC_OPTIONS --verbose --target="c" \
  /mnt/c/2026caps-train/outputs/phase2/model_production.onnx \
  -o /mnt/c/2026caps-train/outputs/phase2/artifacts_M4F_soft_Linear/pose_model.a \
  --cross-compiler="tiarmclang" --cross-compiler-options="$TIARMCLANG_OPTIONS"
```

```powershell
# PowerShell:
Copy-Item "C:\2026caps-train\outputs\phase2\artifacts_M4F_soft_Linear\pose_model.a" `
          "C:\Users\user\workspace_pose\pose_and_fall_demo_xwrL6432\model\pose_model.a" -Force
Copy-Item "C:\2026caps-train\outputs\phase2\artifacts_M4F_soft_Linear\tvmgen_default.h" `
          "C:\Users\user\workspace_pose\pose_and_fall_demo_xwrL6432\model\tvmgen_default.h" -Force
```

CCS: Build → uniflash → Industrial Visualizer 또는 Pi gui_lite.py → CSV → chip_baseline_eval.py

---

## 11. 시연 (팀 내부, 내일) 시 최소 데모 시나리오

**3분 데모**:
1. 한 사람이 칩 앞에 서기 → Industrial Visualizer 가 STANDING 표시
2. 그 사람이 걷기 시작 → WALKING 으로 전환
3. 그 사람이 의자에 앉기 → SITTING
4. 그 사람이 매트에 눕기 → LYING
5. **그 사람이 빠르게 쓰러지기 (안전하게 매트 위) → FALLING 알람**

**시연 메시지**: "우리가 학습시킨 v2 모델이 PC LOPO 92% recall 이었고, 같은 모델이 칩에서 실시간 5클래스 분류 동작함."

---

## 12. 회의 후 다음 라운드 작업 (참고)

- 시연 환경 정량 데이터 수집 → chip_baseline 측정
- Pi 안전필터 구현 (height drop heuristic)
- 노인 1명 포함 추가 데이터 수집
- (선택) Frame-level retrain — 시연 환경 데이터 확보 후
