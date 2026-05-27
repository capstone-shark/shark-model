"""
Frame-level annotation via heuristic.

각 세션 안에서 phase 추정:
  - FALLING 세션: standing → falling → lying 의 3-phase 분할
  - LYING 세션: standing → transition → lying
  - WALKING 세션: standing → walking
  - SITTING 세션: standing → sitting
  - STANDING 세션: 전체 standing (분할 불필요)

핵심 신호: posz의 smoothed gradient (높이 급강하 = transition)

출력: outputs/annotations/frame_labels.csv
  columns: session_path, person, original_class, frame_idx, frame_label
"""

import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent  # repo root (src/ 상위)
DATA = ROOT / "2026dataset_1차"
OUT = ROOT / "outputs" / "annotations"
OUT.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {"STANDING": 0, "SITTING": 1, "LYING": 2, "FALLING": 3, "WALKING": 4}

# Heuristic 파라미터
SMOOTH_WIN = 3                # posz smoothing window
FALL_PRE_FRAMES = 3           # fall 중심 이전 N frames도 falling으로
FALL_POST_FRAMES = 4          # fall 중심 이후 N frames도 falling으로
MIN_POSZ_DROP = 0.10          # 이 이상 떨어져야 fall로 인정 (m)
LYING_POSZ_QUANTILE = 0.30    # 하위 30% posz는 lying으로 간주
WALK_VEL_THRESHOLD = 0.05     # |vel| > 이 값이면 walking 활성


def smooth(x, w):
    if len(x) < w:
        return x.copy()
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def detect_fall_phase(df):
    """FALLING 세션에서 fall 발생 구간 추정 → frame index 리스트.
    Returns: (onset_idx, offset_idx, confidence)
    """
    n = len(df)
    if n < 8:
        return None
    posz = df["posz"].values.astype(np.float64)
    velz = df["velz"].values.astype(np.float64) if "velz" in df.columns else np.zeros(n)
    accz = df["accz"].values.astype(np.float64) if "accz" in df.columns else np.zeros(n)

    posz_s = smooth(posz, SMOOTH_WIN)
    velz_abs_s = smooth(np.abs(velz), SMOOTH_WIN)

    # frame-to-frame 변화
    dposz = np.diff(posz_s, prepend=posz_s[0])

    # Fall moment 후보: posz가 가장 빠르게 떨어지는 frame
    fall_center = int(np.argmin(dposz))   # 가장 negative한 dposz

    # 보조 신호: |velz| 피크 시점
    velz_peak = int(np.argmax(velz_abs_s))

    # Fall 신호 검증: 전체 세션 동안 posz의 총 drop 양
    posz_total_drop = posz_s.max() - posz_s.min()

    # confidence
    if posz_total_drop < MIN_POSZ_DROP:
        # 신호 약함 — 보수적으로 mid frame 사용
        center = n // 2
        confidence = "weak"
    elif abs(fall_center - velz_peak) <= 5:
        # 두 신호가 일치
        center = (fall_center + velz_peak) // 2
        confidence = "high"
    else:
        # 신호 불일치 — posz 기반 우선
        center = fall_center
        confidence = "medium"

    onset = max(0, center - FALL_PRE_FRAMES)
    offset = min(n - 1, center + FALL_POST_FRAMES)

    return {
        "onset": onset,
        "offset": offset,
        "center": int(center),
        "confidence": confidence,
        "posz_total_drop": float(posz_total_drop),
        "n_frames": n,
    }


def annotate_session(df, original_class):
    """세션 전체 → frame별 라벨 array.
    각 frame: STANDING(0) / FALLING(3) / LYING(2) / SITTING(1) / WALKING(4) 중 하나.
    """
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.int32), {}

    posz = df["posz"].values.astype(np.float64)
    velz = df["velz"].values.astype(np.float64) if "velz" in df.columns else np.zeros(n)
    velx = df["velx"].values.astype(np.float64) if "velx" in df.columns else np.zeros(n)
    vely = df["vely"].values.astype(np.float64) if "vely" in df.columns else np.zeros(n)

    labels = np.full(n, CLASS_NAMES["STANDING"], dtype=np.int32)  # default standing
    meta = {"original_class": original_class, "n_frames": n}

    if original_class == "FALLING":
        # standing → falling → lying
        fall = detect_fall_phase(df)
        if fall is None:
            # 너무 짧은 세션 — 전체 fall로
            labels[:] = CLASS_NAMES["FALLING"]
            meta["detection"] = "too_short_all_fall"
            return labels, meta

        # onset 이전: standing
        labels[:fall["onset"]] = CLASS_NAMES["STANDING"]
        # onset ~ offset: falling
        labels[fall["onset"]:fall["offset"]+1] = CLASS_NAMES["FALLING"]
        # offset 이후: lying
        labels[fall["offset"]+1:] = CLASS_NAMES["LYING"]
        meta.update(fall)

    elif original_class == "LYING":
        # 처음엔 standing 일 수도, 그러나 가운데~끝은 lying
        # 간단한 휴리스틱: posz가 평균보다 충분히 낮은 frames만 lying
        posz_median = np.median(posz)
        # 충분히 낮은 posz = lying (예: median 이하 + posz_min 근처)
        lying_threshold = posz_median - 0.5 * np.std(posz)  # 평균보다 0.5*std 아래
        is_low = posz < lying_threshold
        # 안정적 lying 구간 찾기 (연속 N frames 이상)
        # 단순: 첫 low frame 부터 끝까지 lying, 그 이전은 standing
        low_starts = np.where(is_low)[0]
        if len(low_starts) > 0:
            lying_start = max(0, low_starts[0] - 1)
            labels[:lying_start] = CLASS_NAMES["STANDING"]
            labels[lying_start:] = CLASS_NAMES["LYING"]
            meta["lying_start_frame"] = int(lying_start)
        else:
            # low 감지 실패 → 전체 lying 추정 (보수)
            labels[:] = CLASS_NAMES["LYING"]
            meta["detection"] = "no_low_posz_detected"

    elif original_class == "WALKING":
        # 처음엔 standing, 움직임 시작하면 walking
        vel_mag = np.sqrt(velx**2 + vely**2)
        vel_mag_s = smooth(vel_mag, SMOOTH_WIN)
        is_moving = vel_mag_s > WALK_VEL_THRESHOLD
        move_starts = np.where(is_moving)[0]
        if len(move_starts) > 0:
            walk_start = move_starts[0]
            labels[:walk_start] = CLASS_NAMES["STANDING"]
            labels[walk_start:] = CLASS_NAMES["WALKING"]
            meta["walk_start_frame"] = int(walk_start)
        else:
            labels[:] = CLASS_NAMES["WALKING"]
            meta["detection"] = "no_motion_detected"

    elif original_class == "SITTING":
        # 처음엔 standing, posz가 중간 정도로 떨어지면 sitting
        # 단순: posz 변화 안정될 때부터 sitting
        posz_s = smooth(posz, SMOOTH_WIN)
        dposz = np.abs(np.diff(posz_s, prepend=posz_s[0]))
        # dposz 안정화 시점 (movement 끝남)
        movement_ends = np.where(dposz < 0.02)[0]
        if len(movement_ends) > 0 and len(movement_ends) > n * 0.3:
            # 절반 정도 도달한 시점에 sitting 시작
            sit_start = max(0, n // 3)
            labels[:sit_start] = CLASS_NAMES["STANDING"]
            labels[sit_start:] = CLASS_NAMES["SITTING"]
            meta["sit_start_frame"] = int(sit_start)
        else:
            labels[:] = CLASS_NAMES["SITTING"]
            meta["detection"] = "could_not_detect_transition"

    elif original_class == "STANDING":
        labels[:] = CLASS_NAMES["STANDING"]

    return labels, meta


def main():
    persons = ["JSM_dataset", "JYC_dataset", "SJY_dataset"]
    person_short = {"JSM_dataset": "JSM", "JYC_dataset": "JYC", "SJY_dataset": "SJY"}

    all_rows = []
    summary = {
        "sessions_annotated": 0,
        "sessions_failed": 0,
        "label_distribution_before": Counter(),
        "label_distribution_after": Counter(),
        "fall_detection_confidence": Counter(),
    }

    for pd_name in persons:
        person = person_short[pd_name]
        for class_dir in (DATA / pd_name).iterdir():
            if not class_dir.is_dir() or class_dir.name == "setup_photos":
                continue
            cls_name = class_dir.name
            label_cls = "LYING" if cls_name == "addtional_LYING" else cls_name
            if label_cls not in CLASS_NAMES:
                continue
            for session_dir in class_dir.iterdir():
                if not session_dir.is_dir():
                    continue
                training_csv = list(session_dir.glob("*_training.csv"))
                if not training_csv:
                    continue
                csv_path = training_csv[0]
                try:
                    df = pd.read_csv(csv_path, engine="python")
                except Exception:
                    summary["sessions_failed"] += 1
                    continue
                if len(df) == 0:
                    continue
                # 노트북 valid row 필터와 유사: posz가 NaN 아닌 frames
                df = df.dropna(subset=["posz"]).reset_index(drop=True)
                if len(df) == 0:
                    summary["sessions_failed"] += 1
                    continue

                labels, meta = annotate_session(df, label_cls)

                for frame_idx, lbl in enumerate(labels):
                    all_rows.append({
                        "session_path": str(csv_path),
                        "person": person,
                        "original_class": label_cls,
                        "frame_idx": frame_idx,
                        "frame_label_idx": int(lbl),
                    })
                    summary["label_distribution_before"][label_cls] += 1
                    summary["label_distribution_after"][list(CLASS_NAMES.keys())[lbl]] += 1

                summary["sessions_annotated"] += 1
                if "confidence" in meta:
                    summary["fall_detection_confidence"][meta["confidence"]] += 1

    out_csv = OUT / "frame_labels.csv"
    pd.DataFrame(all_rows).to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Saved frame labels: {out_csv}")
    print(f"\nSessions annotated: {summary['sessions_annotated']}")
    print(f"Sessions failed: {summary['sessions_failed']}")
    print(f"\nLabel distribution BEFORE (session-level, frame counts):")
    total_before = sum(summary["label_distribution_before"].values())
    for cls in ["STANDING", "SITTING", "LYING", "FALLING", "WALKING"]:
        n = summary["label_distribution_before"].get(cls, 0)
        print(f"  {cls:10s}: {n:6d} ({100*n/max(1,total_before):5.1f}%)")
    print(f"\nLabel distribution AFTER (frame-level after heuristic):")
    total_after = sum(summary["label_distribution_after"].values())
    for cls in ["STANDING", "SITTING", "LYING", "FALLING", "WALKING"]:
        n = summary["label_distribution_after"].get(cls, 0)
        print(f"  {cls:10s}: {n:6d} ({100*n/max(1,total_after):5.1f}%)")
    print(f"\nFALLING detection confidence:")
    for k, v in summary["fall_detection_confidence"].items():
        print(f"  {k}: {v}")

    # JSON summary 저장
    summary["label_distribution_before"] = dict(summary["label_distribution_before"])
    summary["label_distribution_after"] = dict(summary["label_distribution_after"])
    summary["fall_detection_confidence"] = dict(summary["fall_detection_confidence"])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
