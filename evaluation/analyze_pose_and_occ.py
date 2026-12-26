#!/usr/bin/env python3
"""Quick Task 4 (pose bins) & Task 5 (occlusion luminance/ratio) analysis on Phase 2 CSVs."""
import csv, json
from pathlib import Path
import numpy as np

AUDIT_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "final_audit"

def load(name):
    with open(AUDIT_DIR / name, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

nthu = load("phase2_nthu_telemetry.csv")
uta = load("phase2_uta_telemetry.csv")

# Task 4: Pose bins on NTHU
pose_stats = {}
for label, cond in [
    ("frontal_p<=10_y<=15", lambda r: abs(float(r["pitch"])) <= 10 and abs(float(r["yaw"])) <= 15),
    ("pitch_down_p<-10", lambda r: float(r["pitch"]) < -10),
    ("pitch_up_p>10", lambda r: float(r["pitch"]) > 10),
    ("off_yaw_|y|>20", lambda r: abs(float(r["yaw"])) > 20),
]:
    sub = [r for r in nthu if cond(r)]
    d = [float(r["ear"]) for r in sub if int(r["gt"]) == 1]
    a = [float(r["ear"]) for r in sub if int(r["gt"]) == 0]
    pose_stats[label] = {
        "n": len(sub),
        "n_drowsy": len(d),
        "n_alert": len(a),
        "ear_drowsy_med": round(float(np.median(d)), 3) if d else None,
        "ear_alert_med": round(float(np.median(a)), 3) if a else None,
        "sq18_AND_rec": round(100.0 * sum(1 for r in sub if int(r["gt"]) == 1 and float(r["psqL"]) >= 0.5 and float(r["psqR"]) >= 0.5) / max(1, len(d)), 2),
        "sq18_AVG_rec": round(100.0 * sum(1 for r in sub if int(r["gt"]) == 1 and 0.5 * (float(r["psqL"]) + float(r["psqR"])) >= 0.5) / max(1, len(d)), 2),
        "sq18_AVG_fpr": round(100.0 * sum(1 for r in sub if int(r["gt"]) == 0 and 0.5 * (float(r["psqL"]) + float(r["psqR"])) >= 0.5) / max(1, len(a)), 2),
    }

# Subject baseline pitch
subj_pitch = {}
for s in sorted({r["subj"] for r in nthu}):
    ps = [float(r["pitch"]) for r in nthu if r["subj"] == s]
    ys = [float(r["yaw"]) for r in nthu if r["subj"] == s]
    subj_pitch[s] = {"pitch_med": round(float(np.median(ps)), 2), "pitch_p10": round(float(np.percentile(ps, 10)), 2), "yaw_med": round(float(np.median(ys)), 2)}

# Task 5: eye_face_ratio & dark-pixel stats for unoccluded NTHU/UTA
ratios_uta = [float(r["eye_face_ratio"]) for r in uta]
ratios_nthu = [float(r["eye_face_ratio"]) for r in nthu]
# What % triggers under: current vs face_ratio < 0.45 vs eye_mean < 45 & face_ratio < 0.55?
occ_sweep = {}
for max_ratio in [10.0, 0.65, 0.55, 0.50, 0.45, 0.40]:
    # proxy: current single-frame occ_single_trig AND eye_face_ratio < max_ratio
    u_fp = sum(1 for r in uta if int(r["occ_single_trig"]) == 1 and float(r["eye_face_ratio"]) < max_ratio)
    n_fp = sum(1 for r in nthu if int(r["occ_single_trig"]) == 1 and float(r["eye_face_ratio"]) < max_ratio)
    occ_sweep[str(max_ratio)] = {"uta_fp_n": u_fp, "uta_fp_pct": round(100.0 * u_fp / len(uta), 2), "nthu_fp_n": n_fp, "nthu_fp_pct": round(100.0 * n_fp / len(nthu), 2)}

out = {
    "task4_pose_bins": pose_stats,
    "task4_subject_pitch": subj_pitch,
    "task5_unoccluded_eye_face_ratio_pcts": {
        "uta_min_p01_p05_p10_med": [round(float(x), 3) for x in [min(ratios_uta), np.percentile(ratios_uta, 1), np.percentile(ratios_uta, 5), np.percentile(ratios_uta, 10), np.median(ratios_uta)]],
        "nthu_min_p01_p05_p10_med": [round(float(x), 3) for x in [min(ratios_nthu), np.percentile(ratios_nthu, 1), np.percentile(ratios_nthu, 5), np.percentile(ratios_nthu, 10), np.median(ratios_nthu)]],
    },
    "task5_occ_sweep_by_ratio": occ_sweep,
}
(AUDIT_DIR / "phase2_pose_and_occ.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
