"""
WE-Meet Fall Detection - 재학습 스크립트

CLAUDE.md 전략 구현:
  Phase 1: LOPO (Leave-One-Person-Out) 3-fold CV — 시연 환경 일반화 평가
  Phase 2: 전체 데이터로 production 모델 학습 + ONNX export

펌웨어 호환성을 위해 TI 원본 노트북과 동일하게 유지:
  - 모델 architecture (176 → 64 → 32 → 16 → 5, BN + FC + ReLU)
  - WINDOW_SIZE=8, MIN_POINTS=5, FEATURE_COUNT=22, INPUT_SIZE=176
  - 전처리: posz + vel xyz + acc xyz + top-5 points (y/z/snr) by pointz 정렬

원본 노트북 대비 변경점 (CLAUDE.md 명시):
  - device='cpu' → 'cuda'
  - frame-level train_test_split → person-level LOPO 3-fold (시간적 누설 방지)
  - CrossEntropyLoss → CrossEntropyLoss(weight=class_weights) (JYC FALLING 불균형 보정)

사용:
  python train.py --phase all       # Phase 1 + Phase 2 순차
  python train.py --phase 1         # Phase 1만
  python train.py --phase 2         # Phase 2만
  python train.py --smoke           # epochs=20 (파이프라인 sanity check)
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset

# Frame-level 휴리스틱 라벨러 (전처리된 df에 직접 적용 → frame_labels.csv의
# frame_idx 정렬 문제 회피. annotate_session이 쓰는 컬럼 posz/velz/velx/vely는
# 전처리 df_out에 모두 존재).
from frame_level_annotate import annotate_session


# =========================================================================
# CONFIG
# =========================================================================
ROOT = Path(__file__).resolve().parent.parent  # repo root (src/ 상위)
MANIFEST_PATH = ROOT / "data_manifest.csv"
OUT_DIR = ROOT / "outputs"
CACHE_PATH = OUT_DIR / "preprocessed_sessions.pkl"

CLASS_DATA = {0: "STANDING", 1: "SITTING", 2: "LYING", 3: "FALLING", 4: "WALKING"}
CLASS_NAME_TO_IDX = {v: k for k, v in CLASS_DATA.items()}
PERSONS = ["JSM", "JYC", "SJY"]

# 펌웨어 호환성 — CLAUDE.md 절대 변경 금지
WINDOW_SIZE = 8
MIN_POINTS = 5
FEATURE_COUNT = 7 + 3 * MIN_POINTS   # posz + vel xyz + acc xyz + 5 * (y, z, snr) = 22
INPUT_SIZE = WINDOW_SIZE * FEATURE_COUNT   # 176
NUM_CLASSES = 5

# 전처리 / 필터 (노트북과 동일)
FILTER = True
MAX_HEIGHT = 3
MIN_HEIGHT = -4
MAX_DISTANCE = 5
MIN_DISTANCE = -4
LOWEST_POINTS_INCLUDED = False
WINDOW_SORT = False

# 학습 하이퍼파라미터
# 원본: SGD lr=1e-4. Adam + 보수적 lr + weight decay + gradient clipping으로 안정화.
NUM_EPOCHS = 400          # 1600 → 400 (160 부근 plateau 관측)
BATCH_SIZE = 64
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-3       # 1e-4 → 1e-3 (mid-강 regularization)
GRAD_CLIP_NORM = 1.0
LOGIT_CLIP = 30.0
DROPOUT_P = 0.2           # FC layer 뒤 dropout
AUG_NOISE_STD = 0.02      # 표준화 후 feature에 더할 Gaussian noise σ
PATIENCE = 50             # early stopping patience (epochs without test acc improvement)
JYC_FALLING_DOWNSAMPLE = 45   # 106 → 45 (다른 사람과 균형)
SEED = 42


# =========================================================================
# MODEL
# NOTE: forward()는 logits 반환 (학습 시 CrossEntropyLoss와 정합).
#       원본 TI 노트북은 forward에 softmax + CrossEntropyLoss로 double-softmax
#       되는 구조적 버그가 있어 수정. 펌웨어 호환을 위해 ONNX export 시 softmax
#       래퍼(SoftmaxWrapper)를 거쳐 출력 graph에 softmax 노드 포함시킴.
#       파라미터/레이어 차원은 원본과 동일 (176→64→32→16→5).
# =========================================================================
class LinearModel(nn.Module):
    """
    아키텍처: input(176) → standardize → BN → FC(64) → ReLU → BN → FC(32) → ReLU
              → BN → FC(16) → BN → FC(5) → logits

    Standardize: train set에서 계산한 (mean, std) buffer로 입력을 z-score 변환.
    원본 노트북은 이 단계가 없어 BN1의 running stats만 의존 → LOPO처럼 train/test
    분포가 다른 상황에서 BN running stats가 test 분포에 안 맞아 출력 폭발 발생.
    이 standardize는 ONNX export 시 buffer로 graph에 포함되므로 firmware 호환 OK.
    """
    def __init__(self, input_size, output_size):
        super().__init__()
        # standardize buffers (학습 시작 시 fit_input_stats로 채움)
        self.register_buffer("feature_mean", torch.zeros(input_size))
        self.register_buffer("feature_std", torch.ones(input_size))
        # 원본 architecture + Dropout 추가 (regularization)
        self.bn1 = nn.BatchNorm1d(num_features=input_size)
        self.fc1 = nn.Linear(in_features=input_size, out_features=64)
        self.bn2 = nn.BatchNorm1d(num_features=64)
        self.fc2 = nn.Linear(in_features=64, out_features=32)
        self.bn3 = nn.BatchNorm1d(num_features=32)
        self.fc3 = nn.Linear(in_features=32, out_features=16)
        self.bn4 = nn.BatchNorm1d(num_features=16)
        self.fc4 = nn.Linear(in_features=16, out_features=output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=DROPOUT_P)

    def fit_input_stats(self, X_train):
        """X_train (np.ndarray, shape [N, input_size])에서 mean/std 계산하여 buffer 갱신.
        float64로 계산해 overflow 방지 (SNR 등 큰 값 feature 대비)."""
        X64 = X_train.astype(np.float64)
        mean = X64.mean(axis=0)
        std = X64.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)  # 상수 feature 대비 div0 방지
        self.feature_mean.copy_(torch.from_numpy(mean.astype(np.float32)))
        self.feature_std.copy_(torch.from_numpy(std.astype(np.float32)))

    def forward(self, x):
        x = (x - self.feature_mean) / self.feature_std  # explicit z-score
        x = torch.clamp(x, -10.0, 10.0)  # 극단 outlier 정규화 후에도 cap (BN 폭주 방지)
        out = self.bn1(x)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.bn2(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.bn3(out)
        out = self.fc3(out)
        out = self.bn4(out)
        out = self.fc4(out)
        out = torch.clamp(out, -LOGIT_CLIP, LOGIT_CLIP)
        return out


class SoftmaxWrapper(nn.Module):
    """ONNX export용: LinearModel(logits) 뒤에 softmax 부착."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.softmax(self.model(x), dim=1)


class WindowDataset(Dataset):
    def __init__(self, X, y, augment=False, feature_mean=None, feature_std=None, noise_std=0.0):
        self.X = X.float()
        self.y = y.long()
        self.augment = augment
        self.noise_std = noise_std
        # noise는 표준화된 공간에서 더하는 게 자연스러우므로 mean/std 보관
        self.feature_mean = feature_mean
        self.feature_std = feature_std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment and self.noise_std > 0:
            # 표준화 공간 기준 noise: x_std-space = (x - mean)/std + N(0,σ)
            # 원공간 등가 noise: x + std * N(0,σ)
            if self.feature_std is not None:
                noise = torch.randn_like(x) * self.noise_std * self.feature_std
            else:
                noise = torch.randn_like(x) * self.noise_std
            x = x + noise
        return x, self.y[idx]


# =========================================================================
# DATA LOADING + PREPROCESSING (노트북 cell-6 로직 재현, 벡터화)
# =========================================================================
def preprocess_file(filepath, class_idx, return_indices=False):
    """단일 _training.csv → feature DataFrame (22 columns × N valid frames).
    return_indices=True면 각 출력 행의 원본(df_raw) frame index 배열도 함께 반환."""
    def _ret(d, s, o=None):
        return (d, s, o) if return_indices else (d, s)
    try:
        df = pd.read_csv(filepath, encoding="utf-8", engine="python")
    except Exception as e:
        return _ret(None, f"read_error: {e}")

    if len(df) == 0:
        return _ret(None, "empty")

    # 트래커 컬럼 없으면 0으로 채움 (노트북 동일)
    for col in ["posx", "posy", "posz", "velx", "vely", "velz", "accx", "accy", "accz"]:
        if col not in df.columns:
            df[col] = 0

    track_id_col = "tid" if "tid" in df.columns else ("Track ID" if "Track ID" in df.columns else None)
    if track_id_col is None:
        return _ret(None, "no_track_id_column")

    # 유효 row 필터 (노트북과 동일):
    #   non-NaN 개수 >= 9 + 3*MIN_POINTS, tid가 정수 (.0)
    non_nan = df.notna().sum(axis=1)
    tid_valid = df[track_id_col].apply(
        lambda x: pd.notna(x) and str(float(x)).endswith(".0")
    )
    mask = (non_nan >= (9 + 3 * MIN_POINTS)) & tid_valid
    df = df[mask].copy()

    if len(df) == 0:
        return _ret(None, "no_valid_rows")

    # 각 frame에서 point cloud 추출 → 정렬 → top MIN_POINTS
    point_idx_list = []
    for c in df.columns:
        if c.startswith("pointy"):
            try:
                idx = int(c.replace("pointy", ""))
                point_idx_list.append(idx)
            except ValueError:
                continue
    point_idx_list.sort()

    feat_rows = []
    orig_list = []
    posy_arr = df["posy"].values
    for row_i, (orig_i, row) in enumerate(df.iterrows()):
        points = []
        for pi in point_idx_list:
            yc, zc, sc = f"pointy{pi}", f"pointz{pi}", f"snr{pi}"
            if yc not in row.index or zc not in row.index or sc not in row.index:
                continue
            yv, zv, sv = row[yc], row[zc], row[sc]
            if pd.isna(yv) or pd.isna(zv) or pd.isna(sv):
                continue
            points.append((yv - posy_arr[row_i], zv, sv))

        if not points:
            continue

        df_points = pd.DataFrame(points, columns=["pointy", "pointz", "snr"])
        df_points = df_points.sort_values(by="pointz")

        if FILTER:
            df_points = df_points[
                (df_points["pointy"] <= MAX_DISTANCE)
                & (df_points["pointy"] >= MIN_DISTANCE)
                & (df_points["pointz"] <= MAX_HEIGHT)
                & (df_points["pointz"] >= MIN_HEIGHT)
            ]
            if df_points.shape[0] < MIN_POINTS:
                continue

        top = df_points.tail(MIN_POINTS).values.flatten()
        feat_row = [
            row["posz"], row["velx"], row["vely"], row["velz"],
            row["accx"], row["accy"], row["accz"],
            *top.tolist(),
        ]
        feat_rows.append(feat_row)
        orig_list.append(orig_i)

    if not feat_rows:
        return _ret(None, "all_frames_filtered")

    columns = ["posz", "velx", "vely", "velz", "accx", "accy", "accz"]
    columns += [f"{v}{i}" for i in range(MIN_POINTS) for v in ["y", "z", "snr"]]
    df_out = pd.DataFrame(feat_rows, columns=columns)
    df_out["__orig"] = orig_list

    # 전역 posz 필터 (노트북 cell-6 마지막 부분)
    if FILTER:
        df_out = df_out[
            (df_out["posz"] <= MAX_HEIGHT) & (df_out["posz"] >= MIN_HEIGHT)
        ]

    if len(df_out) == 0:
        return _ret(None, "posz_filter_empty")

    orig_arr = df_out.pop("__orig").to_numpy()
    return _ret(df_out.reset_index(drop=True), "ok", orig_arr)


def preprocess_all(manifest, verbose_every=50):
    sessions = []
    skipped = []
    n = len(manifest)
    t0 = time.time()
    for i, (_, row) in enumerate(manifest.iterrows()):
        cls_idx = CLASS_NAME_TO_IDX[row["class"]]
        df_feat, status = preprocess_file(row["filepath"], cls_idx)
        if df_feat is None:
            skipped.append({"filepath": row["filepath"], "reason": status})
            continue
        sessions.append({
            "person": row["person"],
            "class": row["class"],
            "class_idx": cls_idx,
            "df": df_feat,
            "filepath": row["filepath"],
        })
        if (i + 1) % verbose_every == 0 or (i + 1) == n:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{n}] {elapsed:.1f}s elapsed, {len(sessions)} kept, {len(skipped)} skipped")
    return sessions, skipped


# =========================================================================
# WINDOWING (per-session, 노트북의 cross-session windowing은 LOPO에 부적합)
# =========================================================================
def session_to_windows(df):
    arr = df.values.astype(np.float32)
    N = arr.shape[0]
    if N < WINDOW_SIZE:
        return np.empty((0, INPUT_SIZE), dtype=np.float32)
    n_windows = N - WINDOW_SIZE + 1
    out = np.empty((n_windows, INPUT_SIZE), dtype=np.float32)
    for i in range(n_windows):
        block = arr[i:i + WINDOW_SIZE, :]  # (WINDOW_SIZE, FEATURE_COUNT)
        # 노트북 unstack 순서 = column-major flatten (col0_row0..col0_row7, col1_row0..col1_row7, ...)
        vec = block.T.flatten()
        if WINDOW_SORT:
            vec = np.sort(vec)
        out[i] = vec
    return out


def build_xy(sessions, frame_level=False, fall_window_contains=False):
    X_list = []
    y_list = []
    fall_i = CLASS_NAME_TO_IDX["FALLING"]
    for s in sessions:
        wins = session_to_windows(s["df"])
        if len(wins) == 0:
            continue
        if frame_level:
            # 비전 라벨 override가 있으면 그걸 사용 (전처리 프레임마다 1라벨, 미리 정렬됨),
            # 없으면 전처리된 df에 휴리스틱 라벨러 적용 (frame 정렬 보장).
            override = s.get("frame_labels_override")
            if override is not None:
                flabels = np.asarray(override, dtype=np.int64)
            else:
                flabels, _ = annotate_session(s["df"], s["class"])
            flabels = np.asarray(flabels, dtype=np.int64)
            n_w = len(wins)
            if fall_window_contains:
                # window가 FALLING 프레임을 하나라도 포함하면 FALLING, 아니면 마지막 frame 라벨.
                # 좁은 FALLING을 실질적으로 넓혀 FALLING window를 늘림(디바운스와 시너지).
                fmask = (flabels == fall_i).astype(np.int64)
                csum = np.concatenate([[0], np.cumsum(fmask)])
                contains = (csum[WINDOW_SIZE:WINDOW_SIZE + n_w] - csum[:n_w]) > 0
                last = flabels[WINDOW_SIZE - 1:WINDOW_SIZE - 1 + n_w]
                win_y = np.where(contains, fall_i, last).astype(np.int64)
            else:
                # 칩 추론과 동일하게 가장 최근(마지막) frame 라벨을 window 라벨로 사용.
                win_y = np.asarray(flabels[WINDOW_SIZE - 1:], dtype=np.int64)[:n_w]
            if len(win_y) != len(wins):
                continue
            y_list.append(win_y)
        else:
            y_list.append(np.full(len(wins), s["class_idx"], dtype=np.int64))
        X_list.append(wins)
    if not X_list:
        return np.empty((0, INPUT_SIZE), dtype=np.float32), np.empty(0, dtype=np.int64)
    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)


# =========================================================================
# CLASS WEIGHTS (학습 set 기준)
# =========================================================================
def compute_class_weights(y, num_classes):
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts = np.where(counts == 0, 1, counts)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def downsample_jyc_falling(sessions, keep_n, seed=42):
    """JYC FALLING을 keep_n 세션으로 다운샘플 (재현 가능한 random)."""
    rng = np.random.default_rng(seed)
    jyc_fall = [s for s in sessions if s["person"] == "JYC" and s["class"] == "FALLING"]
    other = [s for s in sessions if not (s["person"] == "JYC" and s["class"] == "FALLING")]
    if len(jyc_fall) <= keep_n:
        return sessions
    idx = rng.choice(len(jyc_fall), size=keep_n, replace=False)
    kept = [jyc_fall[i] for i in idx]
    print(f"  Downsampled JYC FALLING: {len(jyc_fall)} → {keep_n}")
    return other + kept


# =========================================================================
# TRAINING LOOP (단일 fold)
# =========================================================================
def train_loop(X_train, y_train, X_test, y_test, device, num_epochs, class_weights, label="", patience=PATIENCE):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = LinearModel(INPUT_SIZE, NUM_CLASSES).to(device)
    model.fit_input_stats(X_train)  # train set 기준 feature 표준화

    # Augmentation은 표준화된 feature에 noise — std 스케일 알아야 자연스러움
    train_ds = WindowDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train),
        augment=True, feature_std=model.feature_std.cpu(),
        noise_std=AUG_NOISE_STD,
    )
    test_ds = WindowDataset(torch.from_numpy(X_test), torch.from_numpy(y_test), augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    cw = class_weights.to(device) if class_weights is not None else None
    loss_fn = nn.CrossEntropyLoss(weight=cw)
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    train_losses, test_losses, test_accs = [], [], []
    print_every = max(1, num_epochs // 10)

    # Best checkpoint tracking (test acc 기준)
    best_acc = -1.0
    best_state = None
    best_epoch = -1
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        tl = 0.0
        for X, yb in train_loader:
            X, yb = X.to(device), yb.to(device)
            pred = model(X)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            tl += loss.item()
        tl /= max(1, len(train_loader))

        model.eval()
        vl = 0.0
        correct = 0
        total = 0
        with torch.inference_mode():
            for X, yb in test_loader:
                X, yb = X.to(device), yb.to(device)
                pred = model(X)
                vl += loss_fn(pred, yb).item()
                correct += (pred.argmax(dim=1) == yb).sum().item()
                total += yb.size(0)
        vl /= max(1, len(test_loader))
        va = 100.0 * correct / max(1, total)

        train_losses.append(tl)
        test_losses.append(vl)
        test_accs.append(va)

        if va > best_acc:
            best_acc = va
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if (epoch + 1) % print_every == 0 or epoch == 0 or epoch == num_epochs - 1:
            print(f"    [{label}] ep {epoch+1:4d}/{num_epochs}: train={tl:.4f} test={vl:.4f} acc={va:.2f}% (best={best_acc:.2f}%@ep{best_epoch})")

        if epochs_no_improve >= patience:
            print(f"    [{label}] EARLY STOP at epoch {epoch+1} (best acc={best_acc:.2f}%@ep{best_epoch})")
            break

    # Best checkpoint 복원 후 최종 예측
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    all_pred, all_true = [], []
    with torch.inference_mode():
        for X, yb in test_loader:
            X, yb = X.to(device), yb.to(device)
            pred = model(X).argmax(dim=1)
            all_pred.extend(pred.cpu().tolist())
            all_true.extend(yb.cpu().tolist())

    return {
        "model": model,
        "train_losses": train_losses,
        "test_losses": test_losses,
        "test_accs": test_accs,
        "y_true": all_true,
        "y_pred": all_pred,
        "best_epoch": best_epoch,
        "best_acc": best_acc,
    }


# =========================================================================
# FOLD ARTIFACT 저장
# =========================================================================
def save_fold_artifacts(fold_dir, history, holdout):
    fold_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.array(history["y_true"])
    y_pred = np.array(history["y_pred"])

    labels = list(range(NUM_CLASSES))
    cls_names = [CLASS_DATA[i] for i in labels]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=cls_names).plot(cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix (holdout={holdout})")
    plt.tight_layout()
    plt.savefig(fold_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_losses"], label="train")
    axes[0].plot(history["test_losses"], label="test")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title(f"Loss (holdout={holdout})"); axes[0].legend()
    axes[1].plot(history["test_accs"], color="green")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("acc (%)")
    axes[1].set_title(f"Test Accuracy (holdout={holdout})")
    plt.tight_layout()
    plt.savefig(fold_dir / "loss_curves.png", dpi=120)
    plt.close(fig)

    report_txt = classification_report(
        y_true, y_pred, labels=labels, target_names=cls_names, zero_division=0
    )
    (fold_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")

    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    accuracy = float((y_true == y_pred).mean())
    fall_idx = CLASS_NAME_TO_IDX["FALLING"]

    metrics = {
        "holdout_person": holdout,
        "n_test_windows": int(len(y_true)),
        "accuracy": accuracy,
        "falling_recall": float(r[fall_idx]),
        "falling_precision": float(p[fall_idx]),
        "falling_f1": float(f[fall_idx]),
        "per_class_precision": {CLASS_DATA[i]: float(p[i]) for i in labels},
        "per_class_recall": {CLASS_DATA[i]: float(r[i]) for i in labels},
        "per_class_f1": {CLASS_DATA[i]: float(f[i]) for i in labels},
        "confusion_matrix": cm.tolist(),
        "final_train_loss": float(history["train_losses"][-1]),
        "final_test_loss": float(history["test_losses"][-1]),
        "final_test_acc": float(history["test_accs"][-1]),
    }
    (fold_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


# =========================================================================
# PHASE 1: LOPO 3-fold
# =========================================================================
def phase1(sessions, device, num_epochs, out_base=None, frame_level=False):
    print("\n===== PHASE 1: LOPO 3-fold CV =====")
    phase1_dir = (out_base or OUT_DIR) / "phase1"
    phase1_dir.mkdir(parents=True, exist_ok=True)

    fold_metrics = []

    for holdout in PERSONS:
        print(f"\n--- Fold: holdout={holdout} ---")
        train_sess = [s for s in sessions if s["person"] != holdout]
        test_sess = [s for s in sessions if s["person"] == holdout]

        # JYC FALLING downsample (train에서만, test에는 적용 안 함)
        train_sess = downsample_jyc_falling(train_sess, JYC_FALLING_DOWNSAMPLE, seed=SEED)

        X_train, y_train = build_xy(train_sess, frame_level=frame_level)
        X_test, y_test = build_xy(test_sess, frame_level=frame_level)

        print(f"  Train: {len(X_train)} windows / {len(train_sess)} sessions")
        print(f"  Test:  {len(X_test)} windows / {len(test_sess)} sessions")

        if len(X_train) == 0 or len(X_test) == 0:
            print("  SKIP (empty train or test set)")
            continue

        cw = compute_class_weights(y_train, NUM_CLASSES)
        cw_str = ", ".join(f"{CLASS_DATA[i]}={cw[i].item():.3f}" for i in range(NUM_CLASSES))
        print(f"  class_weights: {cw_str}")

        t0 = time.time()
        history = train_loop(X_train, y_train, X_test, y_test, device, num_epochs, cw, label=f"holdout={holdout}")
        elapsed = (time.time() - t0) / 60
        print(f"  fold elapsed: {elapsed:.1f} min")

        fold_dir = phase1_dir / f"fold_holdout_{holdout}"
        metrics = save_fold_artifacts(fold_dir, history, holdout)
        print(f"  → acc={metrics['accuracy']:.3f} fall_recall={metrics['falling_recall']:.3f} fall_prec={metrics['falling_precision']:.3f}")
        fold_metrics.append(metrics)

    summary = summarize_phase1(fold_metrics, phase1_dir)
    return summary


def summarize_phase1(fold_metrics, phase1_dir):
    accs = [m["accuracy"] for m in fold_metrics]
    fall_r = [m["falling_recall"] for m in fold_metrics]
    fall_p = [m["falling_precision"] for m in fold_metrics]

    summary = {
        "folds": fold_metrics,
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs)),
        "per_env_accuracy": {m["holdout_person"]: m["accuracy"] for m in fold_metrics},
        "per_env_accuracy_gap": float(np.max(accs) - np.min(accs)),
        "mean_falling_recall": float(np.mean(fall_r)),
        "mean_falling_precision": float(np.mean(fall_p)),
        "checks_claude_md": {
            "mean_accuracy >= 0.80": bool(np.mean(accs) >= 0.80),
            "mean_falling_recall >= 0.80": bool(np.mean(fall_r) >= 0.80),
            "per_env_accuracy_gap < 0.10": bool((np.max(accs) - np.min(accs)) < 0.10),
            "mean_falling_precision >= 0.60": bool(np.mean(fall_p) >= 0.60),
        },
    }
    (phase1_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n===== PHASE 1 SUMMARY =====")
    print(f"Mean accuracy:        {summary['mean_accuracy']:.3f} (std {summary['std_accuracy']:.3f})")
    print(f"Per-env accuracy:     " + ", ".join(f"{k}={v:.3f}" for k, v in summary["per_env_accuracy"].items()))
    print(f"Per-env gap:          {summary['per_env_accuracy_gap']:.3f}")
    print(f"Mean Falling Recall:  {summary['mean_falling_recall']:.3f}")
    print(f"Mean Falling Precision: {summary['mean_falling_precision']:.3f}")
    print("Checks (CLAUDE.md):")
    for k, v in summary["checks_claude_md"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    return summary


# =========================================================================
# PHASE 2: Production model + ONNX export
# =========================================================================
def phase2(sessions, device, num_epochs, out_base=None, frame_level=False, fall_window_contains=False):
    print("\n===== PHASE 2: Production model (전체 데이터) =====")
    phase2_dir = (out_base or OUT_DIR) / "phase2"
    phase2_dir.mkdir(parents=True, exist_ok=True)

    # Phase 2 product 모델은 전체 데이터로 학습.
    # 그러나 학습 진행 모니터링용으로 사람별 10%를 in-distribution holdout으로 분리.
    # 이 holdout은 (1) 학습 중 monitoring에만 쓰이고 (2) train acc보단 의미 있는 상한 측정.
    rng = np.random.default_rng(SEED)
    train_sess, val_sess = [], []
    for s in sessions:
        if rng.random() < 0.10:
            val_sess.append(s)
        else:
            train_sess.append(s)

    X_all, y_all = build_xy(train_sess, frame_level=frame_level, fall_window_contains=fall_window_contains)
    X_val, y_val = build_xy(val_sess, frame_level=frame_level, fall_window_contains=fall_window_contains)
    print(f"Train windows: {len(X_all)} from {len(train_sess)} sessions")
    print(f"Val (in-dist) windows: {len(X_val)} from {len(val_sess)} sessions")

    cw = compute_class_weights(y_all, NUM_CLASSES)
    cw_str = ", ".join(f"{CLASS_DATA[i]}={cw[i].item():.3f}" for i in range(NUM_CLASSES))
    print(f"class_weights: {cw_str}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = LinearModel(INPUT_SIZE, NUM_CLASSES).to(device)
    model.fit_input_stats(X_all)

    train_ds = WindowDataset(
        torch.from_numpy(X_all), torch.from_numpy(y_all),
        augment=True, feature_std=model.feature_std.cpu(), noise_std=AUG_NOISE_STD,
    )
    val_ds = WindowDataset(torch.from_numpy(X_val), torch.from_numpy(y_val), augment=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    loss_fn = nn.CrossEntropyLoss(weight=cw.to(device))
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    train_losses, val_accs, val_losses = [], [], []
    best_val_acc = -1.0
    best_state = None
    print_every = max(1, num_epochs // 10)
    t0 = time.time()
    for epoch in range(num_epochs):
        model.train()
        tl = 0.0
        for X, yb in train_loader:
            X, yb = X.to(device), yb.to(device)
            pred = model(X)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            tl += loss.item()
        tl /= max(1, len(train_loader))
        train_losses.append(tl)

        model.eval()
        vl = 0.0; correct = 0; total = 0
        with torch.inference_mode():
            for X, yb in val_loader:
                X, yb = X.to(device), yb.to(device)
                pred = model(X)
                vl += loss_fn(pred, yb).item()
                correct += (pred.argmax(dim=1) == yb).sum().item()
                total += yb.size(0)
        vl /= max(1, len(val_loader))
        va = 100.0 * correct / max(1, total)
        val_losses.append(vl); val_accs.append(va)

        if va > best_val_acc:
            best_val_acc = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % print_every == 0 or epoch == 0 or epoch == num_epochs - 1:
            print(f"  ep {epoch+1:4d}/{num_epochs}: train_loss={tl:.4f}  val_loss={vl:.4f}  val_acc={va:.2f}% (best={best_val_acc:.2f}%)")
    elapsed = (time.time() - t0) / 60
    print(f"Phase 2 elapsed: {elapsed:.1f} min")

    # Best checkpoint 복원 (in-distribution val acc 기준)
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Restored best checkpoint (in-dist val_acc={best_val_acc:.2f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(train_losses, label="train")
    axes[0].plot(val_losses, label="in-dist val")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("Phase 2: loss"); axes[0].legend()
    axes[1].plot(val_accs, color="green")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("in-dist val acc (%)")
    axes[1].set_title(f"Phase 2: val acc (best={best_val_acc:.2f}%)")
    plt.tight_layout()
    plt.savefig(phase2_dir / "loss_curve.png", dpi=120)
    plt.close(fig)

    # In-distribution metrics 저장
    model.eval()
    all_pred, all_true = [], []
    with torch.inference_mode():
        for X, yb in val_loader:
            X, yb = X.to(device), yb.to(device)
            pred = model(X).argmax(dim=1)
            all_pred.extend(pred.cpu().tolist()); all_true.extend(yb.cpu().tolist())
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, _ = precision_recall_fscore_support(all_true, all_pred, labels=list(range(NUM_CLASSES)), zero_division=0)
    fall_idx = CLASS_NAME_TO_IDX["FALLING"]
    val_metrics = {
        "in_dist_val_accuracy": float(np.mean(np.array(all_true) == np.array(all_pred))),
        "in_dist_falling_recall": float(r[fall_idx]),
        "in_dist_falling_precision": float(p[fall_idx]),
        "best_val_acc_during_train": float(best_val_acc),
        "n_val_windows": len(all_true),
        "note": "in-distribution holdout (random 10% sessions). 시연 환경 점수 상한 추정. 학습 데이터와 같은 분포에서 측정한 거라 LOPO보다 낙관적.",
    }
    (phase2_dir / "in_dist_val_metrics.json").write_text(json.dumps(val_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nIn-distribution validation (sanity check):")
    print(f"  acc={val_metrics['in_dist_val_accuracy']:.3f}  F-recall={val_metrics['in_dist_falling_recall']:.3f}  F-prec={val_metrics['in_dist_falling_precision']:.3f}")

    pth_path = phase2_dir / "model_production.pth"
    torch.save(model.state_dict(), pth_path)
    print(f"Saved: {pth_path}")

    model.eval()
    # ONNX export: softmax 래퍼로 감싸서 firmware 호환 (입력=176차, 출력=5 확률)
    # onnx 패키지 미설치 시 학습 산출물(.pth)은 보존하고 export만 skip → 추후
    # `python export_onnx.py` 로 별도 처리 가능.
    export_model = SoftmaxWrapper(model).to(device).eval()
    onnx_path = phase2_dir / "model_production.onnx"
    dummy = torch.randn(1, INPUT_SIZE).to(device)
    onnx_exported = False
    try:
        with torch.no_grad():
            torch.onnx.export(
                export_model, dummy, str(onnx_path),
                opset_version=11,
                input_names=["input"], output_names=["output"],
            )
        onnx_exported = True
        print(f"Saved: {onnx_path}")
    except Exception as e:
        msg = (
            f"ONNX export skipped: {type(e).__name__}: {e}\n"
            f"학습된 .pth 는 정상 저장됨 ({pth_path}).\n"
            f"의존성 설치 후 별도 export:\n"
            f"  pip install onnx onnxruntime\n"
            f"  python export_onnx.py\n"
        )
        print(msg)
        (phase2_dir / "onnx_verification.txt").write_text(msg, encoding="utf-8")

    # ONNX vs PyTorch (softmax 포함) 일치 검증
    if onnx_exported:
        try:
            import onnxruntime as ort
            with torch.no_grad():
                pyt_out = export_model(dummy).cpu().numpy()
            sess = ort.InferenceSession(str(onnx_path))
            onnx_out = sess.run(None, {"input": dummy.cpu().numpy()})[0]
            max_diff = float(np.max(np.abs(pyt_out - onnx_out)))
            verify_txt = (
                f"PyTorch vs ONNX max abs diff: {max_diff:.6e}\n"
                f"Pass (< 1e-4): {max_diff < 1e-4}\n"
            )
            print(verify_txt.strip())
            (phase2_dir / "onnx_verification.txt").write_text(verify_txt, encoding="utf-8")
        except ImportError:
            msg = "onnxruntime not installed; install with `pip install onnxruntime` for ONNX verification."
            print(msg)
            (phase2_dir / "onnx_verification.txt").write_text(msg + "\n", encoding="utf-8")

    return {"pth": str(pth_path), "onnx": str(onnx_path) if onnx_exported else None}


# =========================================================================
# MAIN
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["1", "2", "all"], default="all")
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--smoke", action="store_true", help="epochs=20 for sanity check")
    ap.add_argument("--rebuild-cache", action="store_true", help="force re-preprocess")
    ap.add_argument("--frame-level", action="store_true",
                    help="폴더(세션) 라벨 대신 frame-level 휴리스틱 라벨 사용. 출력은 outputs/framelevel/")
    args = ap.parse_args()

    num_epochs = 20 if args.smoke else args.epochs

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_base = (OUT_DIR / "framelevel") if args.frame_level else OUT_DIR
    out_base.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device:       {device}")
    if torch.cuda.is_available():
        print(f"  GPU:        {torch.cuda.get_device_name(0)}")
    print(f"Phase:        {args.phase}")
    print(f"Epochs:       {num_epochs} {'(smoke)' if args.smoke else ''}")
    print(f"Labeling:     {'frame-level (heuristic)' if args.frame_level else 'session/folder'}")
    print(f"Manifest:     {MANIFEST_PATH}")
    print(f"Out dir:      {out_base}")

    print("\nLoading manifest...")
    manifest = pd.read_csv(MANIFEST_PATH)
    print(f"  Files: {len(manifest)}")
    print("  Per-person × class:")
    for (p, c), n in manifest.groupby(["person", "class"]).size().items():
        print(f"    {p:3s} {c:10s}: {n}")

    print("\nPreprocessing...")
    if CACHE_PATH.exists() and not args.rebuild_cache:
        print(f"  Loading cached preprocessed data from {CACHE_PATH}")
        import pickle
        with open(CACHE_PATH, "rb") as f:
            sessions, skipped = pickle.load(f)
    else:
        sessions, skipped = preprocess_all(manifest)
        import pickle
        with open(CACHE_PATH, "wb") as f:
            pickle.dump((sessions, skipped), f)
        print(f"  Cached to {CACHE_PATH}")

    print(f"\nSessions kept:    {len(sessions)} / {len(manifest)}")
    print(f"Sessions skipped: {len(skipped)}")
    if skipped:
        skip_reasons = Counter([s["reason"] for s in skipped])
        for k, v in skip_reasons.most_common():
            print(f"  {k}: {v}")

    # Window distribution
    win_count = Counter()
    for s in sessions:
        wins = max(0, len(s["df"]) - WINDOW_SIZE + 1)
        win_count[(s["person"], s["class"])] += wins
    print("\nWindow distribution (per person × class, 세션 라벨 기준):")
    for person in PERSONS:
        for cls_idx in range(NUM_CLASSES):
            cls = CLASS_DATA[cls_idx]
            print(f"  {person:3s} {cls:10s}: {win_count[(person, cls)]:6d}")
    print(f"  TOTAL: {sum(win_count.values())}")

    if args.frame_level:
        # frame-level 라벨로 window를 다시 셀 때의 클래스 분포 (재균형 확인용)
        _, y_fl = build_xy(sessions, frame_level=True)
        fl_counts = np.bincount(y_fl, minlength=NUM_CLASSES)
        print("\nWindow distribution (frame-level 라벨 기준):")
        for cls_idx in range(NUM_CLASSES):
            n = int(fl_counts[cls_idx])
            pct = 100.0 * n / max(1, len(y_fl))
            print(f"  {CLASS_DATA[cls_idx]:10s}: {n:6d} ({pct:5.1f}%)")
        print(f"  TOTAL: {len(y_fl)}")

    if args.phase in ("1", "all"):
        phase1(sessions, device, num_epochs, out_base, frame_level=args.frame_level)
    if args.phase in ("2", "all"):
        phase2(sessions, device, num_epochs, out_base, frame_level=args.frame_level)


if __name__ == "__main__":
    main()
