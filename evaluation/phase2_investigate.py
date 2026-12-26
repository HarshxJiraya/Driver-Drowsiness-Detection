#!/usr/bin/env python3
"""
Phase 2 Deep Diagnostic & Root-Cause Investigation Script (Tasks 1 - 6)
=======================================================================
Collects rich per-frame telemetry across:
1. NTHU-DDD representative sequences spanning ALL 4 subjects (001, 002, 005, 006),
   all 4 scenarios, and glasses/noglasses (plus checks crop geometry variants).
2. Complete UTA-RLDD/test split (909 images: 456 active, 453 fatigue).

Saves:
- evaluation/final_audit/phase2_nthu_telemetry.csv
- evaluation/final_audit/phase2_uta_telemetry.csv
- evaluation/final_audit/phase2_summary.json
- evaluation/final_audit/samples/*.png (FN/FP and MRL visual inspection strips)
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eye_detection import EyeDetector, calculate_ear
from src.eye_inference import EyeInference
from src.face_detection import FaceDetector
from src.head_pose import HeadPoseEstimator
from src.occlusion import OcclusionDetector
from src.yawn_detection import calculate_mar


def get_square_eye_crop(frame, face_landmark, landmark_indices, scale=1.8):
    """Proportional aspect-ratio-preserving square crop centered on eye landmarks."""
    h, w = frame.shape[:2]
    pts = np.array([[face_landmark[i].x * w, face_landmark[i].y * h] for i in landmark_indices], dtype=np.float32)
    cx, cy = pts.mean(axis=0)
    eye_w = float(np.linalg.norm(pts[0] - pts[3]))  # outer to inner corner
    half = int(max(12.0, (eye_w * scale) / 2.0))
    x1 = max(0, int(round(cx)) - half)
    y1 = max(0, int(round(cy)) - half)
    x2 = min(w, int(round(cx)) + half)
    y2 = min(h, int(round(cy)) + half)
    return frame[y1:y2, x1:x2]


def get_cheek_forehead_luminance(frame, face_landmark):
    """Sample non-ocular facial skin (left/right upper cheek & forehead bridge) brightness."""
    h, w = frame.shape[:2]
    # MediaPipe landmarks: 10 (forehead center), 117 (left cheek), 346 (right cheek)
    vals = []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for idx in (10, 117, 346, 50, 280):
        cx = int(face_landmark[idx].x * w)
        cy = int(face_landmark[idx].y * h)
        x1, x2 = max(0, cx - 8), min(w, cx + 8)
        y1, y2 = max(0, cy - 8), min(h, cy + 8)
        patch = gray[y1:y2, x1:x2]
        if patch.size > 0:
            vals.append(float(np.mean(patch)))
    return float(np.mean(vals)) if vals else 128.0


def analyze_frame_features(frame, fd, ed15, ed20, hp, od, inf):
    """Extract full geometric, CNN (pad15 & square1.8), pose, and occlusion stats."""
    res = fd.detect(frame)
    if not res or not res.face_landmarks:
        return None
    lm = res.face_landmarks[0]
    h, w = frame.shape[:2]
    le, re, ear = calculate_ear(lm, w, h)
    mar = calculate_mar(lm, w, h)
    pose = hp.estimate_pose(lm, w, h)
    c15 = ed15.detect(frame, lm)
    l15, r15 = c15["left_eye"], c15["right_eye"]
    lsq = get_square_eye_crop(frame, lm, EyeDetector.LEFT_EYE_LANDMARKS, scale=1.8)
    rsq = get_square_eye_crop(frame, lm, EyeDetector.RIGHT_EYE_LANDMARKS, scale=1.8)

    p15L, p15R = (0.0, 0.0)
    if l15.size > 0 and r15.size > 0:
        (_, _, p15L), (_, _, p15R) = inf.predict_pair(l15, r15)

    psqL, psqR = (0.0, 0.0)
    if lsq.size > 0 and rsq.size > 0:
        (_, _, psqL), (_, _, psqR) = inf.predict_pair(lsq, rsq)

    occ_l = od._analyze_eye_crop(l15)
    occ_r = od._analyze_eye_crop(r15)
    eye_mean = float(np.mean([np.mean(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)) for c in (l15, r15) if c.size > 0])) if (l15.size > 0 and r15.size > 0) else 0.0
    eye_std = float(np.mean([np.std(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)) for c in (l15, r15) if c.size > 0])) if (l15.size > 0 and r15.size > 0) else 0.0
    face_skin_mean = get_cheek_forehead_luminance(frame, lm)

    return {
        "le": le, "re": re, "ear": ear, "mar": mar,
        "pitch": pose["pitch"], "yaw": pose["yaw"], "roll": pose["roll"],
        "p15L": p15L, "p15R": p15R, "psqL": psqL, "psqR": psqR,
        "occ_l": occ_l, "occ_r": occ_r,
        "occ_single_trig": int(((occ_l + occ_r) / 2.0 >= 0.50) and occ_l >= 0.40 and occ_r >= 0.40),
        "eye_mean": eye_mean, "eye_std": eye_std,
        "face_skin_mean": face_skin_mean,
        "eye_face_ratio": eye_mean / max(1.0, face_skin_mean),
        "l15": l15, "r15": r15, "lsq": lsq, "rsq": rsq,
    }


def main():
    out_dir = PROJECT_ROOT / "evaluation" / "final_audit"
    samp_dir = out_dir / "samples"
    samp_dir.mkdir(parents=True, exist_ok=True)

    fd = FaceDetector(running_mode="IMAGE")
    ed15 = EyeDetector(padding=15)
    ed20 = EyeDetector(padding=20)
    hp = HeadPoseEstimator()
    od = OcclusionDetector()
    inf = EyeInference(prefer_tflite=True)

    # Save visual MRL vs NTHU/UTA eye crop comparison strips
    m_a = [cv2.resize(cv2.imread(str(p)), (112, 112)) for p in sorted((PROJECT_ROOT / "data/test/awake").glob("*.png"))[:4]]
    m_s = [cv2.resize(cv2.imread(str(p)), (112, 112)) for p in sorted((PROJECT_ROOT / "data/test/sleepy").glob("*.png"))[:4]]
    cv2.imwrite(str(samp_dir / "mrl_awake_top_sleepy_bottom.png"), np.vstack([np.hstack(m_a), np.hstack(m_s)]))

    # Select balanced NTHU sequences across all 4 subjects (every 3rd frame of ALL 27 sequences ~ 6,000 frames?
    # Better: evaluate ALL frames on 8 core sequences covering 001, 002, 005, 006 x glasses/noglasses x drowsy/alert!)
    target_seqs = [
        "001_glasses_sleepyCombination",
        "001_glasses_nonsleepyCombination",
        "002_noglasses_slowBlinkWithNodding",
        "002_noglasses_nonsleepyCombination",
        "005_glasses_sleepyCombination",
        "005_noglasses_yawning",
        "006_glasses_sleepyCombination",
        "006_glasses_nonsleepyCombination",
    ]
    seq_frames = defaultdict(list)
    for fld, gt in [("drowsy", 1), ("notdrowsy", 0)]:
        for p in (PROJECT_ROOT / "data/NTHU-DDD" / fld).glob("*.jpg"):
            parts = p.stem.split("_")
            sk = f"{parts[0]}_{parts[1]}_{parts[2]}"
            if sk in target_seqs:
                # Subsample stride=2 (~2,800 frames) for deep diagnostic speed while preserving temporal order!
                seq_frames[sk].append((int(parts[3]), p, gt, parts[0], parts[1], parts[2]))

    nthu_rows = []
    fn_saved, fp_saved = 0, 0
    for sk in target_seqs:
        items = sorted(seq_frames[sk], key=lambda x: x[0])[::4]
        f0 = items[0][0]
        print(f"[*] Analyzing NTHU {sk}: n={len(items)} frames (stride=4)...")
        for fn, p, gt, subj, glass, scen in items:
            im = cv2.imread(str(p))
            feat = analyze_frame_features(im, fd, ed15, ed20, hp, od, inf)
            if feat is None:
                continue
            t_sec = (fn - f0) / 30.0
            nthu_rows.append({
                "seq": sk, "subj": subj, "glasses": glass, "scenario": scen,
                "frame_num": fn, "t_sec": round(t_sec, 3), "gt": gt,
                "ear": round(feat["ear"], 4), "mar": round(feat["mar"], 4),
                "pitch": round(feat["pitch"], 2), "yaw": round(feat["yaw"], 2), "roll": round(feat["roll"], 2),
                "p15L": round(feat["p15L"], 4), "p15R": round(feat["p15R"], 4),
                "psqL": round(feat["psqL"], 4), "psqR": round(feat["psqR"], 4),
                "occ_single_trig": feat["occ_single_trig"],
                "eye_mean": round(feat["eye_mean"], 2), "eye_std": round(feat["eye_std"], 2),
                "face_skin_mean": round(feat["face_skin_mean"], 2), "eye_face_ratio": round(feat["eye_face_ratio"], 3),
            })
            # Save representative FN (pad15 predicted Awake while closed/drowsy) & FP strips
            and15 = feat["p15L"] >= 0.5 and feat["p15R"] >= 0.5
            if gt == 1 and (not and15) and feat["ear"] <= 0.18 and fn_saved < 6:
                strip = np.hstack([
                    cv2.resize(feat["l15"], (112, 112)), cv2.resize(feat["r15"], (112, 112)),
                    cv2.resize(feat["lsq"], (112, 112)), cv2.resize(feat["rsq"], (112, 112)),
                ])
                cv2.imwrite(str(samp_dir / f"fn_{fn_saved}_{subj}_ear{feat['ear']:.2f}_p15_{feat['p15L']:.2f}_{feat['p15R']:.2f}_psq_{feat['psqL']:.2f}_{feat['psqR']:.2f}.png"), strip)
                fn_saved += 1
            elif gt == 0 and and15 and fp_saved < 4:
                strip = np.hstack([
                    cv2.resize(feat["l15"], (112, 112)), cv2.resize(feat["r15"], (112, 112)),
                    cv2.resize(feat["lsq"], (112, 112)), cv2.resize(feat["rsq"], (112, 112)),
                ])
                cv2.imwrite(str(samp_dir / f"fp_{fp_saved}_{subj}_ear{feat['ear']:.2f}_p15_{feat['p15L']:.2f}_{feat['p15R']:.2f}_psq_{feat['psqL']:.2f}_{feat['psqR']:.2f}.png"), strip)
                fp_saved += 1

    # Complete UTA-RLDD/test (909 images)
    uta_rows = []
    uta_occ_saved = 0
    for cls_name, gt in [("active", 0), ("fatigue", 1)]:
        files = sorted((PROJECT_ROOT / "data/UTA-RLDD/test" / cls_name).glob("*.jpg"))
        print(f"[*] Analyzing UTA-RLDD/test/{cls_name}: n={len(files)}...")
        for p in files:
            im = cv2.imread(str(p))
            feat = analyze_frame_features(im, fd, ed15, ed20, hp, od, inf)
            if feat is None:
                continue
            uta_rows.append({
                "file": p.name, "gt": gt,
                "ear": round(feat["ear"], 4), "mar": round(feat["mar"], 4),
                "pitch": round(feat["pitch"], 2), "yaw": round(feat["yaw"], 2), "roll": round(feat["roll"], 2),
                "p15L": round(feat["p15L"], 4), "p15R": round(feat["p15R"], 4),
                "psqL": round(feat["psqL"], 4), "psqR": round(feat["psqR"], 4),
                "occ_single_trig": feat["occ_single_trig"],
                "eye_mean": round(feat["eye_mean"], 2), "eye_std": round(feat["eye_std"], 2),
                "face_skin_mean": round(feat["face_skin_mean"], 2), "eye_face_ratio": round(feat["eye_face_ratio"], 3),
            })
            if feat["occ_single_trig"] == 1 and uta_occ_saved < 4:
                strip = np.hstack([cv2.resize(feat["l15"], (112, 112)), cv2.resize(feat["r15"], (112, 112))])
                cv2.imwrite(str(samp_dir / f"uta_occ_fp_{uta_occ_saved}_{cls_name}_em{feat['eye_mean']:.0f}_fm{feat['face_skin_mean']:.0f}.png"), strip)
                uta_occ_saved += 1

    fd.close()

    import csv
    for name, rows in [("phase2_nthu_telemetry.csv", nthu_rows), ("phase2_uta_telemetry.csv", uta_rows)]:
        if rows:
            with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    # Compute summary comparisons right away
    def metrics(yt, yp):
        tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
        fp = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 1)
        tn = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 0)
        fn = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 0)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        return {"n": len(yt), "tp": tp, "fp": fp, "tn": tn, "fn": fn, "prec": round(p * 100, 2), "rec": round(r * 100, 2), "f1": round(f1 * 100, 2), "fpr": round(fpr * 100, 2)}

    summary = {"nthu_n": len(nthu_rows), "uta_n": len(uta_rows)}
    for ds_key, rows in [("nthu", nthu_rows), ("uta", uta_rows)]:
        yt = [r["gt"] for r in rows]
        summary[f"{ds_key}_pad15_AND"] = metrics(yt, [int(r["p15L"] >= 0.5 and r["p15R"] >= 0.5) for r in rows])
        summary[f"{ds_key}_pad15_OR"] = metrics(yt, [int(r["p15L"] >= 0.5 or r["p15R"] >= 0.5) for r in rows])
        summary[f"{ds_key}_pad15_AVG"] = metrics(yt, [int((r["p15L"] + r["p15R"]) / 2.0 >= 0.5) for r in rows])
        summary[f"{ds_key}_sq18_AND"] = metrics(yt, [int(r["psqL"] >= 0.5 and r["psqR"] >= 0.5) for r in rows])
        summary[f"{ds_key}_sq18_OR"] = metrics(yt, [int(r["psqL"] >= 0.5 or r["psqR"] >= 0.5) for r in rows])
        summary[f"{ds_key}_sq18_AVG"] = metrics(yt, [int((r["psqL"] + r["psqR"]) / 2.0 >= 0.5) for r in rows])
        summary[f"{ds_key}_sq18_AVG_or_yawn"] = metrics(yt, [int((r["psqL"] + r["psqR"]) / 2.0 >= 0.5 or r["mar"] > 0.60) for r in rows])
        summary[f"{ds_key}_occ_rate_pct"] = round(100.0 * sum(r["occ_single_trig"] for r in rows) / max(1, len(rows)), 2)

    (out_dir / "phase2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
