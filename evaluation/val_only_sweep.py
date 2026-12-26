#!/usr/bin/env python3
"""
Validation-Only Threshold & Fusion Check (`data/UTA-RLDD/val`, n=1,824)
=======================================================================
Evaluates strictly on `UTA-RLDD/val` (completely disjoint from `UTA-RLDD/test`)
whether threshold adjustments (CNN cutoff, bilateral fusion rule, or early-exit
EAR cutoff) yield meaningful gains or hit the clip-label open-eye ceiling.
Does NOT alter `UTA-RLDD/test` or tune test thresholds.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eye_detection import EyeDetector, calculate_ear
from src.eye_inference import EyeInference
from src.face_detection import FaceDetector
from src.occlusion import OcclusionDetector
from src.yawn_detection import calculate_mar


def eval_bin(yt, yp):
    yt = np.asarray(yt, dtype=np.int32)
    yp = np.asarray(yp, dtype=np.int32)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "prec": round(p * 100, 2), "rec": round(r * 100, 2), "f1": round(f1 * 100, 2), "fpr": round(fpr * 100, 2)}


def main():
    val_dir = PROJECT_ROOT / "data" / "UTA-RLDD" / "val"
    files = []
    for cls_name, gt in [("active", 0), ("fatigue", 1)]:
        for p in sorted((val_dir / cls_name).glob("*.jpg")):
            files.append((p, gt))
    print(f"[*] Validation-Only Check on UTA-RLDD/val: n={len(files)} images")

    fd = FaceDetector(running_mode="IMAGE")
    ed = EyeDetector(padding=15, crop_mode="square", square_scale=1.8)
    od = OcclusionDetector()
    inf = EyeInference(prefer_tflite=True)
    fast_interp = tf.lite.Interpreter(model_path=str(inf.model_path), num_threads=min(16, os.cpu_count() or 8))
    in_idx = fast_interp.get_input_details()[0]["index"]
    out_idx = fast_interp.get_output_details()[0]["index"]
    last_shape = None

    records = []
    crops_buf = []
    for p, gt in files:
        im = cv2.imread(str(p))
        if im is None:
            continue
        res = fd.detect(im)
        if not res or not res.face_landmarks:
            records.append({"gt": gt, "face": 0, "ear": 0.0, "mar": 0.0, "occ": 0, "pL": 0.0, "pR": 0.0})
            continue
        lm = res.face_landmarks[0]
        h, w = im.shape[:2]
        _, _, ear = calculate_ear(lm, w, h)
        mar = calculate_mar(lm, w, h)
        crops = ed.detect(im, lm)
        l_eye, r_eye = crops["left_eye"], crops["right_eye"]
        skin = OcclusionDetector.sample_facial_skin_luminance(im, lm)
        l_sc, r_sc = od._analyze_eye_crop(l_eye), od._analyze_eye_crop(r_eye)
        occ = int(((l_sc + r_sc) / 2.0 >= 0.50) and l_sc >= 0.40 and r_sc >= 0.40)
        if occ and skin is not None and skin > 15.0:
            lg = cv2.cvtColor(l_eye, cv2.COLOR_BGR2GRAY)
            rg = cv2.cvtColor(r_eye, cv2.COLOR_BGR2GRAY)
            if (0.5 * (float(np.mean(lg)) + float(np.mean(rg))) / float(skin)) >= od.max_eye_face_ratio:
                occ = 0
        idx = len(records)
        records.append({"gt": gt, "face": 1, "ear": ear, "mar": mar, "occ": occ, "pL": 0.0, "pR": 0.0})
        if l_eye.size > 0 and r_eye.size > 0:
            l_rgb = cv2.resize(cv2.cvtColor(l_eye, cv2.COLOR_BGR2RGB), (224, 224)).astype(np.float32)
            r_rgb = cv2.resize(cv2.cvtColor(r_eye, cv2.COLOR_BGR2RGB), (224, 224)).astype(np.float32)
            crops_buf.append((idx, l_rgb, r_rgb))
    fd.close()

    for s in range(0, len(crops_buf), 32):
        chunk = crops_buf[s : s + 32]
        arr = []
        for _, l_rgb, r_rgb in chunk:
            arr.append(l_rgb); arr.append(r_rgb)
        b = np.stack(arr, axis=0)
        if list(b.shape) != last_shape:
            fast_interp.resize_tensor_input(in_idx, list(b.shape))
            fast_interp.allocate_tensors()
            last_shape = list(b.shape)
        fast_interp.set_tensor(in_idx, b)
        fast_interp.invoke()
        probs = fast_interp.get_tensor(out_idx).ravel()
        for k, (ridx, _, _) in enumerate(chunk):
            records[ridx]["pL"] = float(probs[2 * k])
            records[ridx]["pR"] = float(probs[2 * k + 1])

    yt = [r["gt"] for r in records]
    candidates = {
        "current_default (t_open=0.28, avg>=0.50 & min>=0.25)": lambda r: r["face"] and not r["occ"] and ((r["ear"] <= 0.28 and 0.5 * (r["pL"] + r["pR"]) >= 0.50 and min(r["pL"], r["pR"]) >= 0.25) or r["mar"] > 0.60),
        "no_min_gate (t_open=0.28, avg>=0.50)": lambda r: r["face"] and not r["occ"] and ((r["ear"] <= 0.28 and 0.5 * (r["pL"] + r["pR"]) >= 0.50) or r["mar"] > 0.60),
        "relaxed_prob_0.40 (t_open=0.28, avg>=0.40)": lambda r: r["face"] and not r["occ"] and ((r["ear"] <= 0.28 and 0.5 * (r["pL"] + r["pR"]) >= 0.40) or r["mar"] > 0.60),
        "higher_exit_0.32 (t_open=0.32, avg>=0.50 & min>=0.25)": lambda r: r["face"] and not r["occ"] and ((r["ear"] <= 0.32 and 0.5 * (r["pL"] + r["pR"]) >= 0.50 and min(r["pL"], r["pR"]) >= 0.25) or r["mar"] > 0.60),
        "or_fusion (t_open=0.28, max>=0.50)": lambda r: r["face"] and not r["occ"] and ((r["ear"] <= 0.28 and max(r["pL"], r["pR"]) >= 0.50) or r["mar"] > 0.60),
        "always_on_no_exit (avg>=0.50 & min>=0.25)": lambda r: r["face"] and not r["occ"] and ((0.5 * (r["pL"] + r["pR"]) >= 0.50 and min(r["pL"], r["pR"]) >= 0.25) or r["mar"] > 0.60),
    }
    res_out = {
        "n_total": len(records),
        "n_faces": sum(r["face"] for r in records),
        "val_false_occ_pct": round(100.0 * sum(r["occ"] for r in records) / max(1, len(records)), 2),
        "val_closed_ear<=0.18": eval_bin(
            [r["gt"] for r in records if r["face"] and r["ear"] <= 0.18],
            [int(0.5 * (r["pL"] + r["pR"]) >= 0.50 and min(r["pL"], r["pR"]) >= 0.25) for r in records if r["face"] and r["ear"] <= 0.18],
        ),
        "val_threshold_sweep": {name: eval_bin(yt, [int(fn(r)) for r in records]) for name, fn in candidates.items()},
    }
    (PROJECT_ROOT / "evaluation" / "final_audit" / "val_only_sweep.json").write_text(json.dumps(res_out, indent=2), encoding="utf-8")
    print(json.dumps(res_out, indent=2))


if __name__ == "__main__":
    main()
