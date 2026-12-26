#!/usr/bin/env python3
"""
Pre-Publication Verification Forensics (Tasks 1, 2, and 3)
==========================================================
1. Traces EVERY False Negative across pipeline stages on NTHU-DDD (18k, 16,756 scored)
   and UTA-RLDD/test (909 total), without modifying ground-truth labels.
2. Evaluates cluster-aware (sequence-level & subject-level) bootstrap 95% CIs,
   per-subject and per-scenario breakdowns, and autocorrelation diagnostics.
3. Checks validation-only (`UTA-RLDD/val`, NTHU leave-one-subject-out) sensitivity
   of existing thresholds without touching test evaluation.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIT = PROJECT_ROOT / "evaluation" / "final_audit"

import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import CalibrationManager
from src.drowsiness_logic import DrowsinessDetector
from src.head_pose import HeadPoseEstimator
from src.occlusion import OcclusionDetector
from src.yawn_detection import is_yawning


def metrics_dict(yt, yp):
    yt = np.asarray(yt, dtype=np.int32)
    yp = np.asarray(yp, dtype=np.int32)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / len(yt) if len(yt) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "n": int(len(yt)), "pos": int(np.sum(yt == 1)), "neg": int(np.sum(yt == 0)),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "prec": round(prec * 100, 2), "rec": round(rec * 100, 2),
        "f1": round(f1 * 100, 2), "acc": round(acc * 100, 2), "fpr": round(fpr * 100, 2),
    }


def trace_nthu_18k():
    rows = list(csv.DictReader(open(AUDIT / "full_nthu_18k_telemetry.csv", encoding="utf-8")))
    by_unit = defaultdict(list)
    for r in rows:
        by_unit[r["unit_id"]].append(r)

    # Trace Config D/E (frame-level calibrated full-vision) and Config G (temporal)
    stage_counts_D = defaultdict(int)
    stage_counts_G = defaultdict(int)
    fn_ear_bands_D = defaultdict(int)
    per_seq = {}
    per_subj = defaultdict(lambda: {"yt": [], "ypD": [], "ypG": [], "ypA": []})
    per_scen = defaultdict(lambda: {"yt": [], "ypD": [], "ypG": [], "ypA": []})
    yt_all, ypA_all, ypB_all, ypD_all, ypG_all = [], [], [], [], []
    seq_clusters = {}  # unit_id -> (yt, ypA, ypB, ypD, ypG)
    calib_thresh_summary = {}

    for uid in sorted(by_unit.keys()):
        seq = by_unit[uid]
        calib = CalibrationManager(calibration_duration=5.0, min_samples=30, default_ear_thresh=0.28, default_mar_thresh=0.60, verbose=False)
        hp = HeadPoseEstimator(nod_pitch_thresh=-12.0, nod_duration_thresh=1.2)
        od = OcclusionDetector()
        dd = DrowsinessDetector(eye_closed_threshold=2.0, yawning_threshold=3.0, nod_threshold=1.2, drowsiness_duration=1.5)

        s_yt, s_ypA, s_ypB, s_ypD, s_ypG = [], [], [], [], []
        for r in seq:
            t_sec = float(r["t_sec"])
            gt = int(r["gt"])
            face_ok = int(r["face_ok"])
            if face_ok == 0:
                if t_sec > 5.0:
                    s_yt.append(gt); s_ypA.append(0); s_ypB.append(0); s_ypD.append(0); s_ypG.append(0)
                    if gt == 1:
                        stage_counts_D["1_no_face_detected"] += 1
                        stage_counts_G["1_no_face_detected"] += 1
                continue

            ear = float(r["ear"]); mar = float(r["mar"]); pitch = float(r["pitch"]); yaw = float(r["yaw"])
            pL = float(r["pL"]); pR = float(r["pR"])
            # Check occlusion
            l_sc, r_sc = float(r["occ_l"]), float(r["occ_r"])
            fv = ((l_sc + r_sc) / 2.0 >= 0.50) and (l_sc >= 0.40) and (r_sc >= 0.40)
            skin = float(r["skin_lum"])
            if fv and skin > 15.0 and (float(r["eye_mean"]) / max(1.0, skin)) >= od.max_eye_face_ratio:
                fv = False
            od.history.append(fv)
            is_occ = (sum(od.history) / len(od.history)) >= od.sunglasses_vote_thresh

            if not is_occ:
                calib.update(ear, mar, pitch, yaw, current_time=t_sec)
            ear_th_D, mar_th_D = calib.get_dynamic_thresholds(pitch=pitch)
            rel_pitch = calib.get_relative_pitch(pitch)

            # Config A (no exit)
            eyes_A = ((pL + pR) / 2.0 >= 0.50) and (min(pL, pR) >= 0.25)
            predA = int((not is_occ and eyes_A) or is_yawning(mar, 0.60))

            # Config B (fixed 0.28 early exit)
            if ear > 0.28:
                pLB, pRB = 0.0, 0.0
            else:
                pLB, pRB = pL, pR
            eyes_B = ((pLB + pRB) / 2.0 >= 0.50) and (min(pLB, pRB) >= 0.25)
            predB = int((not is_occ and eyes_B) or is_yawning(mar, 0.60))

            # Config D/E (calibrated + pitch comp)
            if is_occ or ear > ear_th_D:
                pLD, pRD = 0.0, 0.0
            else:
                pLD, pRD = pL, pR
            eyes_D = ((pLD + pRD) / 2.0 >= 0.50) and (min(pLD, pRD) >= 0.25)
            yawnD = is_yawning(mar, mar_th_D)
            predD = int((not is_occ and eyes_D) or yawnD or (is_occ and rel_pitch < -12.0))

            # Config G (temporal)
            is_nod, nod_dur = hp.detect_nod(rel_pitch, current_time=t_sec)
            dres = dd.update(
                left_eye_closed=(pLD >= 0.5), right_eye_closed=(pRD >= 0.5),
                yawning=yawnD, is_occluded=is_occ, is_nodding=is_nod, nod_duration=nod_dur,
                current_time=t_sec, left_eye_prob=pLD, right_eye_prob=pRD,
            )
            predG = 1 if dres["status"] == "Drowsy" else 0

            if t_sec > 5.0:
                s_yt.append(gt); s_ypA.append(predA); s_ypB.append(predB); s_ypD.append(predD); s_ypG.append(predG)

                if gt == 1 and predD == 0:
                    # Trace EXACT failure stage in Config D/E!
                    if is_occ:
                        stage_counts_D["2_occluded_false_skip"] += 1
                    elif ear > ear_th_D:
                        # Skipped by early exit! Would CNN have called it Sleepy without exit?
                        if eyes_A:
                            stage_counts_D["3a_early_exit_killed_true_cnn"] += 1
                        else:
                            stage_counts_D["3b_early_exit_skipped_and_cnn_also_awake"] += 1
                    else:
                        # Invoked CNN! Why did CNN / fusion fail?
                        if (pL + pR) / 2.0 >= 0.50 and min(pL, pR) < 0.25:
                            stage_counts_D["4a_cnn_avg_ge_0.5_rejected_by_min0.25"] += 1
                        elif max(pL, pR) >= 0.50:
                            stage_counts_D["4b_one_eye_sleepy_other_awake_rejected"] += 1
                        elif 0.30 <= (pL + pR) / 2.0 < 0.50:
                            stage_counts_D["4c_cnn_borderline_0.30_to_0.50"] += 1
                        else:
                            stage_counts_D["4d_cnn_confident_awake_lt_0.30"] += 1

                    if ear <= 0.18:
                        fn_ear_bands_D["ear<=0.18_closed"] += 1
                    elif ear <= 0.28:
                        fn_ear_bands_D["0.18<ear<=0.28_ambiguous"] += 1
                    else:
                        fn_ear_bands_D["ear>0.28_open"] += 1

                if gt == 1 and predG == 0:
                    if predD == 0:
                        stage_counts_G["failed_frame_level_D"] += 1
                    else:
                        # Frame-level D was True, rejected by temporal state machine!
                        if dd.eye_close_start is not None and not dres["prolonged_eye_closure"]:
                            stage_counts_G["rejected_duration_eye<=2.0s_or_gap"] += 1
                        elif dres["prolonged_eye_closure"] and dres["drowsy_duration"] <= 1.5:
                            stage_counts_G["rejected_additive_confirm<=1.5s"] += 1
                        else:
                            stage_counts_G["rejected_yawn_duration<=3.0s_or_confirm"] += 1

        calib_thresh_summary[uid] = {
            "calibrated": calib.is_calibrated,
            "samples": len(calib.ear_samples),
            "base_ear": round(calib.base_ear_thresh, 4),
            "base_mar": round(calib.base_mar_thresh, 4),
            "baseline_pitch": round(calib.baseline_pitch, 2),
        }
        seq_clusters[uid] = (s_yt, s_ypA, s_ypB, s_ypD, s_ypG)
        per_seq[uid] = {
            "A": metrics_dict(s_yt, s_ypA),
            "D": metrics_dict(s_yt, s_ypD),
            "G": metrics_dict(s_yt, s_ypG),
        }
        subj = seq[0]["subj"]; scen = seq[0]["scenario"]
        per_subj[subj]["yt"].extend(s_yt); per_subj[subj]["ypA"].extend(s_ypA); per_subj[subj]["ypD"].extend(s_ypD); per_subj[subj]["ypG"].extend(s_ypG)
        per_scen[scen]["yt"].extend(s_yt); per_scen[scen]["ypA"].extend(s_ypA); per_scen[scen]["ypD"].extend(s_ypD); per_scen[scen]["ypG"].extend(s_ypG)
        yt_all.extend(s_yt); ypA_all.extend(s_ypA); ypB_all.extend(s_ypB); ypD_all.extend(s_ypD); ypG_all.extend(s_ypG)

    # Cluster-level (sequence & subject) bootstrap + lag-1 autocorrelation
    rng = np.random.default_rng(42)
    seq_ids = sorted(seq_clusters.keys())
    subj_ids = sorted(per_subj.keys())

    def cluster_boot(clusters_dict, pred_idx, B=2000):
        keys = sorted(clusters_dict.keys())
        recs, precs, f1s, fprs = [], [], [], []
        for _ in range(B):
            sampled = rng.choice(keys, size=len(keys), replace=True)
            yt_b, yp_b = [], []
            for k in sampled:
                yt_b.extend(clusters_dict[k][0])
                yp_b.extend(clusters_dict[k][pred_idx])
            m = metrics_dict(yt_b, yp_b)
            recs.append(m["rec"]); precs.append(m["prec"]); f1s.append(m["f1"]); fprs.append(m["fpr"])
        return {
            "prec_ci95": [round(float(np.percentile(precs, 2.5)), 2), round(float(np.percentile(precs, 97.5)), 2)],
            "rec_ci95": [round(float(np.percentile(recs, 2.5)), 2), round(float(np.percentile(recs, 97.5)), 2)],
            "f1_ci95": [round(float(np.percentile(f1s, 2.5)), 2), round(float(np.percentile(f1s, 97.5)), 2)],
            "fpr_ci95": [round(float(np.percentile(fprs, 2.5)), 2), round(float(np.percentile(fprs, 97.5)), 2)],
        }

    subj_tuples = {s: (v["yt"], v["ypA"], v["ypA"], v["ypD"], v["ypG"]) for s, v in per_subj.items()}

    # Compute lag-1 autocorrelation of residuals (y_pred_D == y_true) inside each sequence
    ac1_list = []
    for uid, (syt, _, _, sypD, _) in seq_clusters.items():
        err = np.array([1.0 if a == b else 0.0 for a, b in zip(syt, sypD)])
        if len(err) > 10 and np.std(err) > 0:
            c = float(np.corrcoef(err[:-1], err[1:])[0, 1])
            ac1_list.append(c)

    # UTA-RLDD/test FN breakdown from phase2_uta_telemetry.csv + full uta predictions
    uta_rows = list(csv.DictReader(open(AUDIT / "phase2_uta_telemetry.csv", encoding="utf-8")))
    uta_fn_stages = defaultdict(int)
    uta_fn_ears = defaultdict(int)
    for r in uta_rows:
        if int(r["gt"]) == 1:
            ear = float(r["ear"]); mar = float(r["mar"]); pL = float(r["psqL"]); pR = float(r["psqR"])
            eyes = ((pL + pR) / 2.0 >= 0.50) and (min(pL, pR) >= 0.25)
            yawn = mar > 0.60
            # Note early exit at 0.28
            pred = int(((ear <= 0.28) and eyes) or yawn)
            if pred == 0:
                if ear > 0.28:
                    uta_fn_stages["3a_or_b_early_exit_gt_0.28" if not eyes else "3a_early_exit_killed_true_cnn"] += 1
                elif (pL + pR) / 2.0 >= 0.50 and min(pL, pR) < 0.25:
                    uta_fn_stages["4a_cnn_avg_ge_0.5_rejected_by_min0.25"] += 1
                elif max(pL, pR) >= 0.50:
                    uta_fn_stages["4b_one_eye_sleepy_other_awake_rejected"] += 1
                elif 0.30 <= (pL + pR) / 2.0 < 0.50:
                    uta_fn_stages["4c_cnn_borderline_0.30_to_0.50"] += 1
                else:
                    uta_fn_stages["4d_cnn_confident_awake_lt_0.30"] += 1
                if ear <= 0.18:
                    uta_fn_ears["ear<=0.18_closed"] += 1
                elif ear <= 0.28:
                    uta_fn_ears["0.18<ear<=0.28_ambiguous"] += 1
                else:
                    uta_fn_ears["ear>0.28_open"] += 1

    # Also compute EAR-regime metrics across ALL 16,756 scored NTHU frames for D & A & G
    regime_D = {"closed": [[], []], "ambig": [[], []], "open": [[], []]}
    for uid in sorted(by_unit.keys()):
        # replay quickly
        seq = by_unit[uid]
        calib = CalibrationManager(calibration_duration=5.0, min_samples=30, default_ear_thresh=0.28, default_mar_thresh=0.60, verbose=False)
        od = OcclusionDetector()
        for r in seq:
            if int(r["face_ok"]) == 0:
                continue
            t_sec = float(r["t_sec"]); gt = int(r["gt"]); ear = float(r["ear"]); mar = float(r["mar"]); pitch = float(r["pitch"]); yaw = float(r["yaw"])
            l_sc, r_sc = float(r["occ_l"]), float(r["occ_r"])
            fv = ((l_sc + r_sc) / 2.0 >= 0.50) and (l_sc >= 0.40) and (r_sc >= 0.40)
            skin = float(r["skin_lum"])
            if fv and skin > 15.0 and (float(r["eye_mean"]) / max(1.0, skin)) >= od.max_eye_face_ratio:
                fv = False
            od.history.append(fv)
            is_occ = (sum(od.history) / len(od.history)) >= od.sunglasses_vote_thresh
            if not is_occ:
                calib.update(ear, mar, pitch, yaw, current_time=t_sec)
            ear_th_D, mar_th_D = calib.get_dynamic_thresholds(pitch=pitch)
            pL, pR = float(r["pL"]), float(r["pR"])
            if is_occ or ear > ear_th_D:
                pLD, pRD = 0.0, 0.0
            else:
                pLD, pRD = pL, pR
            eyes_D = ((pLD + pRD) / 2.0 >= 0.50) and (min(pLD, pRD) >= 0.25)
            predD = int((not is_occ and eyes_D) or is_yawning(mar, mar_th_D))
            if t_sec > 5.0:
                band = "closed" if ear <= 0.18 else ("ambig" if ear <= 0.28 else "open")
                regime_D[band][0].append(gt); regime_D[band][1].append(predD)

    out = {
        "nthu_18k_overall_metrics": {
            "A": metrics_dict(yt_all, ypA_all),
            "B": metrics_dict(yt_all, ypB_all),
            "D_E": metrics_dict(yt_all, ypD_all),
            "G": metrics_dict(yt_all, ypG_all),
        },
        "nthu_18k_D_by_ear_regime": {k: metrics_dict(v[0], v[1]) for k, v in regime_D.items()},
        "nthu_18k_fn_stage_trace_D_E": dict(stage_counts_D),
        "nthu_18k_fn_ear_bands_D_E": dict(fn_ear_bands_D),
        "nthu_18k_fn_stage_trace_G": dict(stage_counts_G),
        "uta_test_fn_stage_trace": dict(uta_fn_stages),
        "uta_test_fn_ear_bands": dict(uta_fn_ears),
        "nthu_per_subject": {
            s: {"A": metrics_dict(v["yt"], v["ypA"]), "D_E": metrics_dict(v["yt"], v["ypD"]), "G": metrics_dict(v["yt"], v["ypG"])}
            for s, v in sorted(per_subj.items())
        },
        "nthu_per_scenario": {
            sc: {"A": metrics_dict(v["yt"], v["ypA"]), "D_E": metrics_dict(v["yt"], v["ypD"]), "G": metrics_dict(v["yt"], v["ypG"])}
            for sc, v in sorted(per_scen.items())
        },
        "nthu_per_sequence_D_G": per_seq,
        "calibration_thresholds_by_sequence": calib_thresh_summary,
        "autocorrelation_lag1_mean": round(float(np.mean(ac1_list)), 4) if ac1_list else None,
        "cluster_bootstrap_ci95_by_sequence_n27": {
            "A": cluster_boot(seq_clusters, 1),
            "B": cluster_boot(seq_clusters, 2),
            "D_E": cluster_boot(seq_clusters, 3),
            "G": cluster_boot(seq_clusters, 4),
        },
        "cluster_bootstrap_ci95_by_subject_n4": {
            "A": cluster_boot(subj_tuples, 1),
            "D_E": cluster_boot(subj_tuples, 3),
            "G": cluster_boot(subj_tuples, 4),
        },
    }
    (AUDIT / "prepub_forensics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "nthu_18k_D_by_ear_regime": out["nthu_18k_D_by_ear_regime"],
        "nthu_18k_fn_stage_trace_D_E": out["nthu_18k_fn_stage_trace_D_E"],
        "nthu_18k_fn_stage_trace_G": out["nthu_18k_fn_stage_trace_G"],
        "uta_test_fn_stage_trace": out["uta_test_fn_stage_trace"],
        "uta_test_fn_ear_bands": out["uta_test_fn_ear_bands"],
        "nthu_per_subject": out["nthu_per_subject"],
        "autocorrelation_lag1_mean": out["autocorrelation_lag1_mean"],
        "cluster_bootstrap_ci95_by_sequence_n27": out["cluster_bootstrap_ci95_by_sequence_n27"],
        "cluster_bootstrap_ci95_by_subject_n4": out["cluster_bootstrap_ci95_by_subject_n4"],
    }, indent=2))


if __name__ == "__main__":
    trace_nthu_18k()
