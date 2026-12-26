#!/usr/bin/env python3
"""
Full-Scale Complete NTHU-DDD Evaluation (All 27 Sequences, 18,000 Frames, 30 FPS)
================================================================================
Processes ALL 18,000 frames across all 27 NTHU-DDD image sequences sequentially at
exact native 30 FPS timestamps without any subsampling, caching per-frame geometry,
head pose, facial-skin-normalized occlusion telemetry, and TFLite `predict_pair`
scores so that ALL ablation configurations (EAR-Only, A, B, C, D, E, F, G) are
evaluated strictly on identical post-5s scored frames with 0% leakage.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.ablation_eval import (
    ABLATION_CONFIGS,
    CALIBRATION_DURATION_SEC,
    DEFAULT_NOD_PITCH,
    FIXED_EAR_THRESH,
    FIXED_MAR_THRESH,
    compute_binary_metrics,
    discover_nthu_units,
)
from src.calibration import CalibrationManager
from src.drowsiness_logic import DrowsinessDetector
from src.eye_detection import EyeDetector, calculate_ear
from src.eye_inference import EyeInference
from src.face_detection import FaceDetector
from src.head_pose import HeadPoseEstimator
from src.occlusion import OcclusionDetector
from src.yawn_detection import calculate_mar, is_yawning


def extract_full_nthu_telemetry(nthu_dir, out_csv_path):
    """Run MediaPipe VIDEO mode + geometry + fast batched TFLite sq18 EyeInference over ALL 27 NTHU sequences."""
    import tensorflow as tf

    mode, units = discover_nthu_units(nthu_dir)
    print(f"[*] Full NTHU-DDD extraction: {len(units)} sequences (mode={mode})")

    inf = EyeInference(prefer_tflite=True)
    # Multi-threaded XNNPACK interpreter for fast sequence-batched full-18k ground scoring,
    # alongside measured single-frame pair latency from `before_after_sanity`.
    fast_interp = tf.lite.Interpreter(
        model_path=str(inf.model_path),
        num_threads=min(16, os.cpu_count() or 8),
    )
    in_idx = fast_interp.get_input_details()[0]["index"]
    out_idx = fast_interp.get_output_details()[0]["index"]
    last_b_shape = None

    ed = EyeDetector(padding=15, crop_mode="square", square_scale=1.8)
    hp = HeadPoseEstimator(nod_pitch_thresh=DEFAULT_NOD_PITCH, nod_duration_thresh=1.2)
    od = OcclusionDetector()

    rows = []
    t_all = time.perf_counter()

    for idx, u in enumerate(units, 1):
        fd = FaceDetector(running_mode="VIDEO")
        fd.detect(np.zeros((240, 320, 3), dtype=np.uint8), timestamp_ms=0)
        frames = u["frames"]
        f0 = frames[0][0]
        last_ts_ms = 0
        seq_t0 = time.perf_counter()
        seq_detected = 0
        seq_rows = []
        seq_crops = []  # parallel list of (seq_row_idx, l_rgb224, r_rgb224)

        try:
            for fn, img_path, gt in frames:
                now_sec = (fn - f0) / 30.0
                ts_ms = max(last_ts_ms + 1, int(round(now_sec * 1000.0)) + 1)
                last_ts_ms = ts_ms
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue

                t0 = time.perf_counter()
                res = fd.detect(frame, timestamp_ms=ts_ms)
                fe_ms = (time.perf_counter() - t0) * 1000.0

                if res is None or not res.face_landmarks:
                    seq_rows.append({
                        "unit_id": u["unit_id"], "subj": u["subject"], "glasses": u["glasses_cond"],
                        "scenario": u["scenario"], "frame_num": fn, "t_sec": round(now_sec, 4), "gt": gt,
                        "face_ok": 0, "ear": 0.0, "mar": 0.0, "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                        "occ_l": 0.0, "occ_r": 0.0, "eye_mean": 0.0, "skin_lum": 0.0,
                        "pL": 0.0, "pR": 0.0, "fe_ms": round(fe_ms, 3), "cnn_ms": 0.0,
                    })
                    continue

                seq_detected += 1
                lm = res.face_landmarks[0]
                h, w = frame.shape[:2]

                t_geom0 = time.perf_counter()
                pose = hp.estimate_pose(lm, w, h)
                _, _, avg_ear = calculate_ear(lm, w, h)
                mar = calculate_mar(lm, w, h)
                crops = ed.detect(frame, lm)
                l_eye, r_eye = crops["left_eye"], crops["right_eye"]
                skin_lum = OcclusionDetector.sample_facial_skin_luminance(frame, lm) or 0.0
                occ_l = od._analyze_eye_crop(l_eye)
                occ_r = od._analyze_eye_crop(r_eye)
                eye_mean = 0.0
                valid_crops = (l_eye is not None and l_eye.size > 0 and r_eye is not None and r_eye.size > 0)
                if valid_crops:
                    eye_mean = 0.5 * (
                        float(np.mean(cv2.cvtColor(l_eye, cv2.COLOR_BGR2GRAY)))
                        + float(np.mean(cv2.cvtColor(r_eye, cv2.COLOR_BGR2GRAY)))
                    )
                geom_ms = (time.perf_counter() - t_geom0) * 1000.0

                r_idx = len(seq_rows)
                seq_rows.append({
                    "unit_id": u["unit_id"], "subj": u["subject"], "glasses": u["glasses_cond"],
                    "scenario": u["scenario"], "frame_num": fn, "t_sec": round(now_sec, 4), "gt": gt,
                    "face_ok": 1, "ear": round(avg_ear, 5), "mar": round(mar, 5),
                    "pitch": round(pose["pitch"], 3), "yaw": round(pose["yaw"], 3), "roll": round(pose["roll"], 3),
                    "occ_l": round(occ_l, 4), "occ_r": round(occ_r, 4),
                    "eye_mean": round(eye_mean, 2), "skin_lum": round(skin_lum, 2),
                    "pL": 0.0, "pR": 0.0,
                    "fe_ms": round(fe_ms + geom_ms, 3), "cnn_ms": 0.0,
                })
                if valid_crops:
                    l_rgb = cv2.resize(cv2.cvtColor(l_eye, cv2.COLOR_BGR2RGB), (224, 224)).astype(np.float32)
                    r_rgb = cv2.resize(cv2.cvtColor(r_eye, cv2.COLOR_BGR2RGB), (224, 224)).astype(np.float32)
                    seq_crops.append((r_idx, l_rgb, r_rgb))
        finally:
            fd.close()

        # Run fast batched TFLite inference for this sequence's eye pairs (chunk=32 pairs = 64 crops)
        batch_pairs = 32
        for s in range(0, len(seq_crops), batch_pairs):
            chunk = seq_crops[s : s + batch_pairs]
            arr = []
            for _, l_rgb, r_rgb in chunk:
                arr.append(l_rgb); arr.append(r_rgb)
            batch_arr = np.stack(arr, axis=0)
            b_shape = list(batch_arr.shape)
            if b_shape != last_b_shape:
                fast_interp.resize_tensor_input(in_idx, b_shape)
                fast_interp.allocate_tensors()
                last_b_shape = b_shape
            t_c0 = time.perf_counter()
            fast_interp.set_tensor(in_idx, batch_arr)
            fast_interp.invoke()
            probs = fast_interp.get_tensor(out_idx).ravel()
            per_pair_ms = ((time.perf_counter() - t_c0) * 1000.0) / len(chunk)
            for k, (r_idx, _, _) in enumerate(chunk):
                seq_rows[r_idx]["pL"] = round(float(probs[2 * k]), 5)
                seq_rows[r_idx]["pR"] = round(float(probs[2 * k + 1]), 5)
                seq_rows[r_idx]["cnn_ms"] = round(per_pair_ms, 3)

        rows.extend(seq_rows)
        print(f"    [{idx:02d}/{len(units)}] {u['unit_id']}: frames={len(frames)}, faces={seq_detected}, wall={time.perf_counter()-seq_t0:.1f}s")

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] Saved {len(rows)} rows to {out_csv_path} in {time.perf_counter()-t_all:.1f}s")
    return rows


def replay_configs_on_18k(rows, out_dir):
    """Deterministically replay EAR-Only and Configs A-G (TFLite backend) across identical post-5s scored frames."""
    by_unit = defaultdict(list)
    for r in rows:
        by_unit[r["unit_id"]].append(r)

    configs_to_run = ["EAR_ONLY"] + list("ABCDEFG")
    summary_rows = []
    preds_payload = {}

    for ck in configs_to_run:
        yt_all, yp_all, ear_all, prob_all, lat_all = [], [], [], [], []
        faces_det = 0
        cnn_inv = 0
        geom_skip = 0
        occ_skip = 0
        occ_trigs = 0
        glasses_units = defaultdict(list)

        for uid in sorted(by_unit.keys()):
            seq_rows = by_unit[uid]
            cfg = ABLATION_CONFIGS["G"] if ck == "EAR_ONLY" else ABLATION_CONFIGS[ck]
            hp = HeadPoseEstimator(nod_pitch_thresh=DEFAULT_NOD_PITCH, nod_duration_thresh=1.2)
            od = OcclusionDetector()
            calib = (
                CalibrationManager(
                    calibration_duration=CALIBRATION_DURATION_SEC,
                    min_samples=30,
                    default_ear_thresh=FIXED_EAR_THRESH,
                    default_mar_thresh=FIXED_MAR_THRESH,
                    verbose=False,
                )
                if (ck != "EAR_ONLY" and cfg.use_calibration)
                else None
            )
            dd = (
                DrowsinessDetector(
                    eye_closed_threshold=2.0,
                    yawning_threshold=3.0,
                    nod_threshold=1.2,
                    drowsiness_duration=1.5,
                )
                if (ck != "EAR_ONLY" and cfg.use_temporal_state_machine)
                else None
            )

            seq_faces = 0
            seq_occ = 0
            for r in seq_rows:
                t_sec = float(r["t_sec"])
                gt = int(r["gt"])
                fe_ms = float(r["fe_ms"])
                cnn_ms = float(r["cnn_ms"])

                if int(r["face_ok"]) == 0:
                    lat_all.append(fe_ms)
                    if t_sec > CALIBRATION_DURATION_SEC:
                        yt_all.append(gt)
                        yp_all.append(0)
                        ear_all.append(None)
                        prob_all.append(None)
                    continue

                faces_det += 1
                seq_faces += 1
                ear = float(r["ear"])
                mar = float(r["mar"])
                pitch = float(r["pitch"])
                yaw = float(r["yaw"])

                if ck == "EAR_ONLY":
                    lat_all.append(fe_ms)
                    geom_skip += 1
                    pred = int((ear <= FIXED_EAR_THRESH) or is_yawning(mar, FIXED_MAR_THRESH))
                    if t_sec > CALIBRATION_DURATION_SEC:
                        yt_all.append(gt)
                        yp_all.append(pred)
                        ear_all.append(ear)
                        prob_all.append(0.0)
                    continue

                # Occlusion check using exact OcclusionDetector sliding vote + skin ratio
                is_occluded = False
                if cfg.use_occlusion_fallback:
                    l_sc = float(r["occ_l"])
                    r_sc = float(r["occ_r"])
                    frame_vote = ((l_sc + r_sc) / 2.0 >= 0.50) and (l_sc >= 0.40) and (r_sc >= 0.40)
                    skin = float(r["skin_lum"])
                    if frame_vote and skin > 15.0:
                        if (float(r["eye_mean"]) / max(1.0, skin)) >= od.max_eye_face_ratio:
                            frame_vote = False
                    od.history.append(frame_vote)
                    is_occluded = (sum(od.history) / len(od.history)) >= od.sunglasses_vote_thresh
                if is_occluded:
                    occ_trigs += 1
                    seq_occ += 1

                if calib is not None:
                    if not is_occluded:
                        calib.update(ear, mar, pitch, yaw, current_time=t_sec)
                    ear_thresh, mar_thresh = calib.get_dynamic_thresholds(
                        pitch=pitch if cfg.use_pitch_comp else calib.baseline_pitch
                    )
                    rel_pitch = calib.get_relative_pitch(pitch)
                else:
                    ear_thresh, mar_thresh = FIXED_EAR_THRESH, FIXED_MAR_THRESH
                    rel_pitch = pitch

                yawning = is_yawning(mar, threshold=mar_thresh)
                pL, pR = float(r["pL"]), float(r["pR"])

                if is_occluded:
                    occ_skip += 1
                    used_cnn = False
                    pL_eff, pR_eff = 0.0, 0.0
                    l_cls = r_cls = False
                elif cfg.early_exit and ear > ear_thresh:
                    geom_skip += 1
                    used_cnn = False
                    pL_eff, pR_eff = 0.0, 0.0
                    l_cls = r_cls = False
                else:
                    cnn_inv += 1
                    used_cnn = True
                    pL_eff, pR_eff = pL, pR
                    l_cls = pL >= 0.5
                    r_cls = pR >= 0.5

                lat_all.append(fe_ms + (cnn_ms if used_cnn else 0.0))

                if cfg.use_temporal_state_machine:
                    is_nod, nod_dur = hp.detect_nod(rel_pitch, current_time=t_sec)
                    dres = dd.update(
                        left_eye_closed=l_cls,
                        right_eye_closed=r_cls,
                        yawning=yawning,
                        is_occluded=is_occluded,
                        is_nodding=is_nod,
                        nod_duration=nod_dur,
                        current_time=t_sec,
                        left_eye_prob=pL_eff,
                        right_eye_prob=pR_eff,
                    )
                    pred = 1 if dres["status"] == "Drowsy" else 0
                else:
                    nod_frame = (is_occluded and (rel_pitch < DEFAULT_NOD_PITCH)) if cfg.use_occlusion_fallback else False
                    eyes_closed = ((pL_eff + pR_eff) / 2.0 >= 0.50) and (min(pL_eff, pR_eff) >= 0.25)
                    pred = int((not is_occluded and eyes_closed) or yawning or nod_frame)

                if t_sec > CALIBRATION_DURATION_SEC:
                    yt_all.append(gt)
                    yp_all.append(pred)
                    ear_all.append(ear)
                    prob_all.append(0.5 * (pL_eff + pR_eff))

            if seq_rows[0]["glasses"] == "glasses" and seq_faces > 0:
                glasses_units[uid].append(100.0 * seq_occ / seq_faces)

        m = compute_binary_metrics(yt_all, yp_all)
        avg_ms = float(np.mean(lat_all)) if lat_all else 0.0
        clear_glasses_fpr = round(float(np.mean([v[0] for v in glasses_units.values()])), 2) if glasses_units else 0.0

        summary_rows.append({
            "dataset": "NTHU-DDD (Full 18k)",
            "config": ck,
            "backend": "Geometry-Only" if ck == "EAR_ONLY" else "TFLite-XNNPACK (18k replay)",
            "total_frames": len(rows),
            "scored_frames": m["n"],
            "faces_detected": faces_det,
            "cnn_invocation_rate_pct": round(100.0 * cnn_inv / max(1, faces_det), 2),
            "geom_early_exit_pct": round(100.0 * geom_skip / max(1, faces_det), 2),
            "occlusion_skip_pct": round(100.0 * occ_skip / max(1, faces_det), 2),
            "total_cnn_skip_rate_pct": round(100.0 * (geom_skip + occ_skip) / max(1, faces_det), 2),
            "replayed_avg_ms": round(avg_ms, 2),
            "replayed_p50_ms": round(float(np.percentile(lat_all, 50)), 2),
            "replayed_p95_ms": round(float(np.percentile(lat_all, 95)), 2),
            "replayed_fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
            "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"],
            "precision_pct": round(m["precision"] * 100.0, 2),
            "recall_pct": round(m["recall"] * 100.0, 2),
            "f1_pct": round(m["f1"] * 100.0, 2),
            "accuracy_pct": round(m["accuracy"] * 100.0, 2),
            "fpr_pct": round(m["fpr"] * 100.0, 2),
            "clear_glasses_false_occ_pct": clear_glasses_fpr if (ck != "EAR_ONLY" and ABLATION_CONFIGS[ck].use_occlusion_fallback) else 0.0,
            "false_alarms_per_hr": "N/A",
            "mean_detection_delay_sec": "N/A",
            "event_recall_pct": "N/A",
        })
        preds_payload[ck] = {"y_true": yt_all, "y_pred": yp_all, "ear": ear_all, "prob_pair": prob_all, "latencies_ms": lat_all}

    csv_path = out_dir / "full_nthu_18k_ablation.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    (out_dir / "full_nthu_18k_ablation.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    (out_dir / "full_nthu_18k_predictions.json").write_text(json.dumps(preds_payload), encoding="utf-8")
    print(json.dumps(summary_rows, indent=2))


def main():
    out_dir = PROJECT_ROOT / "evaluation" / "final_audit"
    csv_path = out_dir / "full_nthu_18k_telemetry.csv"
    if csv_path.exists():
        print(f"[*] Loading existing {csv_path}...")
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = extract_full_nthu_telemetry(PROJECT_ROOT / "data" / "NTHU-DDD", csv_path)
    replay_configs_on_18k(rows, out_dir)


if __name__ == "__main__":
    main()
