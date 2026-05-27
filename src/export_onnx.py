"""저장된 .pth → ONNX export + verification.

Phase 2 학습 후 onnx 패키지 미설치로 export만 실패했을 때 별도 실행용.
사용:
    cd C:\\2026caps-train
    python export_onnx.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from train import (
    INPUT_SIZE,
    NUM_CLASSES,
    LinearModel,
    SoftmaxWrapper,
)

ROOT = Path(__file__).resolve().parent.parent  # repo root (src/ 상위)
PHASE2_DIR = ROOT / "outputs" / "phase2"
PTH = PHASE2_DIR / "model_production.pth"
ONNX = PHASE2_DIR / "model_production.onnx"
VERIFY_TXT = PHASE2_DIR / "onnx_verification.txt"


def main():
    assert PTH.exists(), f"{PTH} not found"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = LinearModel(INPUT_SIZE, NUM_CLASSES).to(device)
    sd = torch.load(PTH, map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()

    export_model = SoftmaxWrapper(model).to(device).eval()
    dummy = torch.randn(1, INPUT_SIZE).to(device)

    with torch.no_grad():
        torch.onnx.export(
            export_model, dummy, str(ONNX),
            opset_version=11,
            input_names=["input"], output_names=["output"],
        )
    print(f"Saved: {ONNX}")

    # verification (다양한 input에서 평균/최대 차이 측정)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX))

    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(100):
        x = torch.from_numpy(rng.standard_normal((1, INPUT_SIZE)).astype(np.float32)).to(device)
        with torch.no_grad():
            pyt_out = export_model(x).cpu().numpy()
        onnx_out = sess.run(None, {"input": x.cpu().numpy()})[0]
        diffs.append(float(np.max(np.abs(pyt_out - onnx_out))))

    max_diff = max(diffs)
    mean_diff = float(np.mean(diffs))

    # 추가 sanity: softmax 합이 ~1.0
    sample = sess.run(None, {"input": rng.standard_normal((1, INPUT_SIZE)).astype(np.float32)})[0]
    softmax_sum = float(sample.sum())

    verify_txt = (
        f"ONNX export verification\n"
        f"  Random inputs tested: 100\n"
        f"  PyTorch vs ONNX max abs diff: {max_diff:.6e}\n"
        f"  Mean abs diff (across runs):  {mean_diff:.6e}\n"
        f"  Pass (max < 1e-4): {max_diff < 1e-4}\n"
        f"  Sample softmax sum (expected ~1.0): {softmax_sum:.6f}\n"
        f"  Output classes (index → name): 0=STANDING 1=SITTING 2=LYING 3=FALLING 4=WALKING\n"
        f"  Input shape: (1, {INPUT_SIZE})  / Output shape: (1, {NUM_CLASSES}) softmax probs\n"
    )
    print(verify_txt)
    VERIFY_TXT.write_text(verify_txt, encoding="utf-8")
    print(f"Saved: {VERIFY_TXT}")


if __name__ == "__main__":
    main()
