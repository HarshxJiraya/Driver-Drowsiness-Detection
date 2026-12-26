#!/usr/bin/env python3
"""Offline analytical sweeps (Tasks 1 - 5) over cached Phase 2 CSV telemetry."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = PROJECT_ROOT / "evaluation" / "final_audit"


def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("frame_num", "gt", "occ_single_trig"):
            if k in r:
                r[k] = int(r[k])
        for k in ("t_sec", "ear", "mar", "pitch", "yaw", "roll", "p15L", "p15R", "psqL", "psqR", "eye_mean", "eye_std", "face_skin_mean", "eye_face_ratio"):
            if k in r:
                r[k] = float(r[k])
    return rows


def bin_metrics(yt, yp):
    tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 1)
    tn = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 0)
    fn = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 0)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"n": len(yt), "tp": tp, "fp": fp, "tn": tn, "fn": fn, "prec": round(p * 100, 2), "rec": round(r * 100, 2), "f1": round(f1 * 100, 2), "fpr": round(fpr * 100, 2)}


def main():
    nthu = load_csv(AUDIT_DIR / "phase2_nthu_telemetry.csv")
    uta = load_csv(AUDIT_DIR / "phase2_uta_telemetry.csv")

    analysis = {}

    # 1. Task 1: Per-subject & per-scenario breakdown (pad15_AND vs sq18_AND vs sq18_AVG vs sq18_OR vs sq18_OR+yawn)
    by_subj = defaultdict(list)
    by_scen = defaultdict(list)
    for r in nthu:
        by_subj[r["subj"]].append(r)
        by_scen[r["scenario"]].append(r)

    analysis["task1_nthu_by_subject"] = {}
    for s, rows in sorted(by_subj.items()):
        yt = [r["gt"] for r in rows]
        analysis["task1_nthu_by_subject"][s] = {
            "pad15_AND": bin_metrics(yt, [int(r["p15L"] >= 0.5 and r["p15R"] >= 0.5) for r in rows]),
            "sq18_AND": bin_metrics(yt, [int(r["psqL"] >= 0.5 and r["psqR"] >= 0.5) for r in rows]),
            "sq18_AVG": bin_metrics(yt, [int(0.5 * (r["psqL"] + r["psqR"]) >= 0.5) for r in rows]),
            "sq18_OR": bin_metrics(yt, [int(r["psqL"] >= 0.5 or r["psqR"] >= 0.5) for r in rows]),
            "sq18_AVG_yawn": bin_metrics(yt, [int(0.5 * (r["psqL"] + r["psqR"]) >= 0.5 or r["mar"] > 0.60) for r in rows]),
            "ear_drowsy_med": round(float(np.median([r["ear"] for r in rows if r["gt"] == 1])), 3) if any(r["gt"] == 1 for r in rows) else None,
            "ear_alert_med": round(float(np.median([r["ear"] for r in rows if r["gt"] == 0])), 3) if any(r["gt"] == 0 for r in rows) else None,
        }

    analysis["task1_nthu_by_scenario"] = {}
    for sc, rows in sorted(by_scen.items()):
        yt = [r["gt"] for r in rows]
        analysis["task1_nthu_by_scenario"][sc] = {
            "pad15_AND": bin_metrics(yt, [int(r["p15L"] >= 0.5 and r["p15R"] >= 0.5) for r in rows]),
            "sq18_AVG": bin_metrics(yt, [int(0.5 * (r["psqL"] + r["psqR"]) >= 0.5) for r in rows]),
            "sq18_AVG_yawn": bin_metrics(yt, [int(0.5 * (r["psqL"] + r["psqR"]) >= 0.5 or r["mar"] > 0.60) for r in rows]),
        }

    # Probability threshold & EAR band accuracy (Task 1 & 2)
    analysis["task1_ear_regime_cnn_recall"] = {}
    for name, fn in [
        ("closed_ear<=0.18", lambda r: r["ear"] <= 0.18),
        ("ambig_0.18<ear<=0.28", lambda r: 0.18 < r["ear"] <= 0.28),
        ("open_ear>0.28", lambda r: r["ear"] > 0.28),
    ]:
        sub_n = [r for r in nthu if fn(r)]
        sub_u = [r for r in uta if fn(r)]
        analysis["task1_ear_regime_cnn_recall"][name] = {
            "nthu": {
                "pad15_AND": bin_metrics([r["gt"] for r in sub_n], [int(r["p15L"] >= 0.5 and r["p15R"] >= 0.5) for r in sub_n]),
                "sq18_AVG": bin_metrics([r["gt"] for r in sub_n], [int(0.5 * (r["psqL"] + r["psqR"]) >= 0.5) for r in sub_n]),
            },
            "uta": {
                "pad15_AND": bin_metrics([r["gt"] for r in sub_u], [int(r["p15L"] >= 0.5 and r["p15R"] >= 0.5) for r in sub_u]),
                "sq18_AVG": bin_metrics([r["gt"] for r in sub_u], [int(0.5 * (r["psqL"] + r["psqR"]) >= 0.5) for r in sub_u]),
            },
        }

    # 2. Task 2: Early-exit threshold sweep on sq18_AVG
    analysis["task2_early_exit_sweep"] = {}
    for ds_key, rows in [("nthu", nthu), ("uta", uta)]:
        yt = [r["gt"] for r in rows]
        sw = {}
        for t_open in [0.20, 0.24, 0.26, 0.28, 0.30, 0.33, 0.36, 999.0]:
            cnn_calls = sum(1 for r in rows if r["ear"] <= t_open)
            yp = [int(0.5 * (r["psqL"] + r["psqR"]) >= 0.5) if r["ear"] <= t_open else 0 for r in rows]
            m = bin_metrics(yt, yp)
            m["cnn_pct"] = round(100.0 * cnn_calls / len(rows), 2)
            sw[str(t_open)] = m
        analysis["task2_early_exit_sweep"][ds_key] = sw

    # 3. Task 3: Calibration comparison (None=0.28 vs Old mean-1.8*std [ear>0.18, clip 0.20..0.35] vs Median-MAD [ear>0.10, clip 0.14..0.34])
    by_seq = defaultdict(list)
    for r in nthu:
        by_seq[r["seq"]].append(r)

    calib_res = {"fixed_0.28": [], "old_mean_std": [], "robust_mad": []}
    for seq, rows in sorted(by_seq.items()):
        rows.sort(key=lambda x: x["frame_num"])
        post = [r for r in rows if r["t_sec"] > 5.0]
        warm = [r for r in rows if r["t_sec"] <= 5.0]
        # Old
        old_s = [r["ear"] for r in warm if abs(r["pitch"]) < 18.0 and abs(r["yaw"]) < 45.0 and r["mar"] < 0.45 and r["ear"] > 0.18]
        t_old = float(np.clip(np.mean(old_s) - 1.8 * np.std(old_s), 0.20, 0.35)) if len(old_s) >= 5 else 0.28
        # Robust Median/MAD
        rob_s = [r["ear"] for r in warm if abs(r["pitch"]) < 20.0 and abs(r["yaw"]) < 45.0 and r["mar"] < 0.45 and r["ear"] > 0.10]
        if len(rob_s) >= 5:
            med = float(np.median(rob_s))
            mad = float(np.median(np.abs(np.array(rob_s) - med))) * 1.4826
            t_rob = float(np.clip(med - 1.5 * mad, 0.14, 0.34))
        else:
            t_rob = 0.28

        for key, thr in [("fixed_0.28", 0.28), ("old_mean_std", t_old), ("robust_mad", t_rob)]:
            for r in post:
                yp = int(0.5 * (r["psqL"] + r["psqR"]) >= 0.5) if r["ear"] <= thr else 0
                calib_res[key].append((r["gt"], yp, int(r["ear"] <= thr)))

    analysis["task3_calibration_comp"] = {}
    for k, triples in calib_res.items():
        m = bin_metrics([x[0] for x in triples], [x[1] for x in triples])
        m["cnn_pct"] = round(100.0 * sum(x[2] for x in triples) / len(triples), 2)
        analysis["task3_calibration_comp"][k] = m

    # 4. Task 5: Occlusion eye_mean & eye_face_ratio on triggered vs non-triggered UTA + NTHU
    uta_trig = [r for r in uta if r["occ_single_trig"] == 1]
    uta_ok = [r for r in uta if r["occ_single_trig"] == 0]
    nthu_trig = [r for r in nthu if r["occ_single_trig"] == 1]
    analysis["task5_occlusion_analysis"] = {
        "uta_triggered_n": len(uta_trig),
        "uta_triggered_gt_counts": {"active": sum(1 for r in uta_trig if r["gt"] == 0), "fatigue": sum(1 for r in uta_trig if r["gt"] == 1)},
        "uta_trig_eye_mean_med": round(float(np.median([r["eye_mean"] for r in uta_trig])), 2) if uta_trig else None,
        "uta_trig_face_mean_med": round(float(np.median([r["face_skin_mean"] for r in uta_trig])), 2) if uta_trig else None,
        "uta_trig_ratio_min_med_max": [
            round(float(min(r["eye_face_ratio"] for r in uta_trig)), 3),
            round(float(np.median([r["eye_face_ratio"] for r in uta_trig])), 3),
            round(float(max(r["eye_face_ratio"] for r in uta_trig)), 3),
        ] if uta_trig else None,
        "uta_ok_ratio_med": round(float(np.median([r["eye_face_ratio"] for r in uta_ok])), 3) if uta_ok else None,
        "nthu_triggered_n": len(nthu_trig),
        "nthu_glasses_ratio_p10_med": [
            round(float(np.percentile([r["eye_face_ratio"] for r in nthu if r["glasses"] == "glasses"], 10)), 3),
            round(float(np.median([r["eye_face_ratio"] for r in nthu if r["glasses"] == "glasses"])), 3),
        ],
    }

    (AUDIT_DIR / "phase2_deep_analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()
