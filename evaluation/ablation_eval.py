#!/usr/bin/env python3
"""
Scientifically Audited Offline Evaluation & Ablation Framework (Configs A - G)
==============================================================================
Compares seven strictly isolated pipeline configurations (A through G) under
identical dataset samples, resolutions, and offline video timestamps:

    A : Always-On CNN + Fixed EAR/MAR (Keras, Frame-Level)
    B : Early-Exit CNN + Fixed EAR/MAR (Keras, Frame-Level)
    C : B + Personalized 5s Calibration (Keras, Frame-Level)
    D : C + solvePnP Head-Pose Pitch Compensation (Keras, Frame-Level)
    E : D + Sunglasses/Occlusion Fallback (Keras, Frame-Level)
    F : E + Temporal State Machine (Keras, Temporal-Level)
    G : F + TensorFlow Lite (XNNPACK CPU) Deployment (TFLite, Temporal-Level)

Enforces strict scientific validity checks:
- Unsupervised calibration uses only t <= 5.0 s; ALL configs score identical
  post-warmup frames (t > 5.0 s) to avoid warmup contamination.
- Resets rolling detectors between independent static images to avoid leakage.
- Audits reconstructed .jpg frame-index gaps and marks continuous temporal metrics
  (FA/hr, Detection Delay, Event Recall) as N/A unless true continuous video is used.
- Reports confusion matrices, pose-binned EAR stability, clear-glasses FPR, and
  isolated Keras vs TFLite peak RAM & speedups.
"""

import os

# Enforce deterministic CPU-only execution before importing TensorFlow
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import csv
import gc
import json
import platform
import re
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import psutil
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.dataset_audit import generate_dataset_validation_report
from src.calibration import CalibrationManager
from src.drowsiness_logic import DrowsinessDetector
from src.eye_detection import EyeDetector, calculate_ear
from src.eye_inference import EyeInference
from src.face_detection import FaceDetector
from src.head_pose import HeadPoseEstimator
from src.occlusion import OcclusionDetector
from src.yawn_detection import calculate_mar, is_yawning

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

CALIBRATION_DURATION_SEC = 5.0
FIXED_EAR_THRESH = 0.28
FIXED_MAR_THRESH = 0.60
DEFAULT_NOD_PITCH = -12.0


@dataclass(frozen=True)
class AblationConfig:
    """Strictly single-step isolated ablation specification."""

    key: str
    name: str
    early_exit: bool
    use_calibration: bool
    use_pitch_comp: bool
    use_occlusion_fallback: bool
    use_temporal_state_machine: bool
    prefer_tflite: bool


ABLATION_CONFIGS = {
    "A": AblationConfig(
        key="A",
        name="Config A (Always-On CNN + Fixed EAR)",
        early_exit=False,
        use_calibration=False,
        use_pitch_comp=False,
        use_occlusion_fallback=False,
        use_temporal_state_machine=False,
        prefer_tflite=False,
    ),
    "B": AblationConfig(
        key="B",
        name="Config B (Early-Exit CNN + Fixed EAR)",
        early_exit=True,
        use_calibration=False,
        use_pitch_comp=False,
        use_occlusion_fallback=False,
        use_temporal_state_machine=False,
        prefer_tflite=False,
    ),
    "C": AblationConfig(
        key="C",
        name="Config C (B + Personalized 5s Calibration)",
        early_exit=True,
        use_calibration=True,
        use_pitch_comp=False,
        use_occlusion_fallback=False,
        use_temporal_state_machine=False,
        prefer_tflite=False,
    ),
    "D": AblationConfig(
        key="D",
        name="Config D (C + solvePnP Pitch Compensation)",
        early_exit=True,
        use_calibration=True,
        use_pitch_comp=True,
        use_occlusion_fallback=False,
        use_temporal_state_machine=False,
        prefer_tflite=False,
    ),
    "E": AblationConfig(
        key="E",
        name="Config E (D + Sunglasses/Occlusion Fallback)",
        early_exit=True,
        use_calibration=True,
        use_pitch_comp=True,
        use_occlusion_fallback=True,
        use_temporal_state_machine=False,
        prefer_tflite=False,
    ),
    "F": AblationConfig(
        key="F",
        name="Config F (E + Temporal State Machine [Keras])",
        early_exit=True,
        use_calibration=True,
        use_pitch_comp=True,
        use_occlusion_fallback=True,
        use_temporal_state_machine=True,
        prefer_tflite=False,
    ),
    "G": AblationConfig(
        key="G",
        name="Config G (F + TFLite/XNNPACK Deployment)",
        early_exit=True,
        use_calibration=True,
        use_pitch_comp=True,
        use_occlusion_fallback=True,
        use_temporal_state_machine=True,
        prefer_tflite=True,
    ),
}


def get_cpu_name():
    """Retrieve CPU model string cleanly across Windows and POSIX hosts."""
    if platform.system().lower() == "windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            return str(name).strip()
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def collect_system_specs():
    """Capture hardware and software versions for reproducible Experimental Setup."""
    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "cpu_model": get_cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gb": round(vm.total / (1024 ** 3), 2),
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "opencv_version": cv2.__version__,
        "mediapipe_version": mp.__version__,
        "numpy_version": np.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }


def measure_isolated_runtime_memory(prefer_tflite):
    """Spawn a clean subprocess to measure baseline RSS and Peak Working Set per runtime."""
    code = (
        "import os, json, psutil; "
        "os.environ['CUDA_VISIBLE_DEVICES']='-1'; os.environ['TF_CPP_MIN_LOG_LEVEL']='2'; "
        "from src.eye_inference import EyeInference; "
        "from src.face_detection import FaceDetector; "
        f"inf=EyeInference(prefer_tflite={prefer_tflite}); "
        "fd=FaceDetector(running_mode='IMAGE'); "
        "mi=psutil.Process(os.getpid()).memory_info(); "
        "peak=getattr(mi,'peak_wset', mi.rss)/(1024**2); "
        "rss=mi.rss/(1024**2); "
        "fd.close(); "
        "print(json.dumps({'rss_mb': round(rss, 1), 'peak_wset_mb': round(peak, 1)}))"
    )
    try:
        out = subprocess.check_output(
            [sys.executable, "-c", code],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=120,
        )
        for line in reversed(out.strip().splitlines()):
            if line.strip().startswith("{"):
                return json.loads(line.strip())
    except Exception as exc:
        return {"error": str(exc)}
    return {}


def verify_mrl_label_mapping(eye_inference, max_per_class=10):
    """Verify EyeInference class index 0=Awake and 1=Sleepy matches disk labels."""
    awake_dir = PROJECT_ROOT / "data" / "test" / "awake"
    sleepy_dir = PROJECT_ROOT / "data" / "test" / "sleepy"
    if not awake_dir.exists() or not sleepy_dir.exists():
        return {"verified": False, "reason": "data/test directories missing"}

    awake_files = sorted(awake_dir.glob("*.png"))[:max_per_class]
    sleepy_files = sorted(sleepy_dir.glob("*.png"))[:max_per_class]
    awake_ok = sum(1 for p in awake_files if (im := cv2.imread(str(p))) is not None and eye_inference.predict(im)[0] == "Awake")
    sleepy_ok = sum(1 for p in sleepy_files if (im := cv2.imread(str(p))) is not None and eye_inference.predict(im)[0] == "Sleepy")

    return {
        "verified": (len(awake_files) > 0 and len(sleepy_files) > 0 and awake_ok == len(awake_files) and sleepy_ok == len(sleepy_files)),
        "awake_accuracy": f"{awake_ok}/{len(awake_files)}",
        "sleepy_accuracy": f"{sleepy_ok}/{len(sleepy_files)}",
    }


def compute_binary_metrics(y_true, y_pred):
    """Compute confusion matrix counts and classification metrics cleanly."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    n = len(y_true)
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = ((tp + tn) / n) if n > 0 else 0.0
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "accuracy": acc,
        "fpr": fpr,
    }


def extract_ground_truth_events(timestamps, labels):
    """Extract contiguous positive-label [start_t, end_t] episodes from continuous video labels."""
    events = []
    start_t = None
    for idx, (t, lbl) in enumerate(zip(timestamps, labels)):
        if lbl == 1 and start_t is None:
            start_t = t
        elif lbl != 1 and start_t is not None:
            events.append((start_t, timestamps[idx - 1]))
            start_t = None
    if start_t is not None and timestamps:
        events.append((start_t, timestamps[-1]))
    return events


def compute_temporal_event_metrics(timestamps, y_true, y_pred, is_continuous):
    """
    Compute event-level temporal metrics ONLY when valid continuous video exists.
    On non-continuous/extracted image sets returns strict N/A values.
    """
    if not is_continuous or not timestamps or len(timestamps) != len(y_true):
        return {
            "temporal_metrics_valid": False,
            "false_alarms_per_hr": "N/A",
            "mean_detection_delay_sec": "N/A",
            "event_recall_pct": "N/A",
            "alert_hours": 0.0,
            "false_alarm_events": 0,
            "gt_events": 0,
            "detected_events": 0,
            "delays_sec": [],
        }

    # False alarms per hour on alert frames (rising edge 0 -> 1 where gt == 0)
    fa_events = 0
    prev_pred_on_alert = 0
    alert_sec = 0.0
    for i in range(len(timestamps)):
        dt = (timestamps[i] - timestamps[i - 1]) if i > 0 else 0.0
        if y_true[i] == 0:
            alert_sec += max(0.0, dt)
            if y_pred[i] == 1 and prev_pred_on_alert == 0:
                fa_events += 1
            prev_pred_on_alert = y_pred[i]
        else:
            prev_pred_on_alert = 0

    alert_hr = alert_sec / 3600.0
    fa_hr = round(fa_events / alert_hr, 2) if alert_hr > 0 else "N/A"

    # Ground-truth episode recall & onset delay
    gt_events = extract_ground_truth_events(timestamps, y_true)
    detected = 0
    delays = []
    for ev_start, ev_end in gt_events:
        hit_t = next((t for t, p in zip(timestamps, y_pred) if ev_start <= t <= ev_end and p == 1), None)
        if hit_t is not None:
            detected += 1
            delays.append(hit_t - ev_start)

    ev_recall = round(100.0 * detected / len(gt_events), 2) if gt_events else "N/A"
    mean_delay = round(float(np.mean(delays)), 3) if delays else "N/A"

    return {
        "temporal_metrics_valid": True,
        "false_alarms_per_hr": fa_hr,
        "mean_detection_delay_sec": mean_delay,
        "event_recall_pct": ev_recall,
        "alert_hours": alert_hr,
        "false_alarm_events": fa_events,
        "gt_events": len(gt_events),
        "detected_events": detected,
        "delays_sec": delays,
    }


def parse_uta_video_label(video_path):
    """Parse Alert (0), Low Vigilant (5), and Drowsy (10) from UTA-RLDD raw video filenames."""
    stem = video_path.stem.lower()
    parent = video_path.parent.name.lower()
    for token in (stem, parent):
        if re.search(r"(^|[_\-])10($|[_\-])", token) or "drowsy" in token or "fatigue" in token:
            return 10
        if re.search(r"(^|[_\-])5($|[_\-])", token) or "low" in token:
            return 5
        if re.search(r"(^|[_\-])0($|[_\-])", token) or "alert" in token or "active" in token:
            return 0
    return None


def discover_nthu_units(nthu_dir, max_videos=None):
    """Discover NTHU-DDD videos or ordered subsampled .jpg keyframe sequences."""
    if not nthu_dir.exists():
        return "missing", []

    videos = sorted([p for p in nthu_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS])
    if videos:
        units = []
        for vp in videos:
            name_low = vp.stem.lower()
            parent_low = vp.parent.name.lower()
            has_sunglasses = "sunglass" in name_low or "sunglass" in parent_low
            has_glasses = ("glasses" in name_low and "noglasses" not in name_low) or has_sunglasses
            is_drowsy = "notdrowsy" not in parent_low and "nonsleepy" not in name_low
            units.append({
                "kind": "video",
                "unit_id": vp.stem,
                "path": vp,
                "subject": vp.stem.split("_")[0],
                "glasses_cond": "sunglasses" if has_sunglasses else ("glasses" if has_glasses else "noglasses"),
                "clip_label": 1 if is_drowsy else 0,
            })
        if max_videos:
            d_u = [u for u in units if u["clip_label"] == 1][: max(1, max_videos // 2)]
            a_u = [u for u in units if u["clip_label"] == 0][: max(1, max_videos - len(d_u))]
            units = (d_u + a_u)[:max_videos]
        return "video", units

    if not nthu_dir.exists():
        return "missing", []
    seq_map = defaultdict(list)
    for folder_label, gt_val in [("drowsy", 1), ("notdrowsy", 0)]:
        sub_dir = nthu_dir / folder_label
        if not sub_dir.exists():
            continue
        for img_path in sub_dir.iterdir():
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            parts = img_path.stem.split("_")
            if len(parts) >= 4 and parts[3].isdigit():
                subj, glasses_cond, scenario, frame_num = parts[0], parts[1], parts[2], int(parts[3])
            else:
                subj, glasses_cond, scenario, frame_num = "unknown", "unknown", img_path.stem, 0
            seq_map[f"{subj}_{glasses_cond}_{scenario}"].append((frame_num, img_path, gt_val))

    units = []
    for seq_key in sorted(seq_map.keys()):
        frames = sorted(seq_map[seq_key], key=lambda item: item[0])
        parts = seq_key.split("_", 2)
        f0 = frames[0][0]
        first5_drowsy = any(gt == 1 for fn, _, gt in frames if (fn - f0) / 30.0 <= CALIBRATION_DURATION_SEC)
        units.append({
            "kind": "image_sequence",
            "unit_id": seq_key,
            "subject": parts[0],
            "glasses_cond": parts[1] if len(parts) > 1 else "unknown",
            "scenario": parts[2] if len(parts) > 2 else "unknown",
            "clip_label": 1 if any(gt == 1 for _, _, gt in frames) else 0,
            "calib_window_has_drowsy": first5_drowsy,
            "frames": frames,
            "fps": 30.0,
        })

    if max_videos:
        d_u = [u for u in units if u["clip_label"] == 1]
        a_u = [u for u in units if u["clip_label"] == 0]
        sel = []
        for i in range(max_videos):
            pool = d_u if i % 2 == 0 else a_u
            if i // 2 < len(pool):
                sel.append(pool[i // 2])
        if len(sel) < max_videos:
            sel.extend([u for u in units if u not in sel][: max_videos - len(sel)])
        units = sel[:max_videos]

    return "image_sequence", units


def discover_uta_units(uta_dir, split="test", max_videos=None):
    """Discover UTA-RLDD raw videos or extracted static image splits."""
    if not uta_dir.exists():
        return "missing", []

    videos = sorted([p for p in uta_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS])
    if videos:
        units = []
        for vp in videos:
            lbl = parse_uta_video_label(vp)
            if lbl is None:
                continue
            units.append({
                "kind": "video",
                "unit_id": f"{vp.parent.name}_{vp.stem}",
                "path": vp,
                "uta_label": lbl,
                "clip_label": 1 if lbl == 10 else (0 if lbl == 0 else -1),
            })
        if max_videos:
            a_u = [u for u in units if u["uta_label"] == 0][: max(1, max_videos // 2)]
            d_u = [u for u in units if u["uta_label"] == 10][: max(1, max_videos - len(a_u))]
            units = (d_u + a_u)[:max_videos]
        return "video", units

    target_splits = ["train", "val", "test"] if split == "all" else [split]
    units = []
    for sp in target_splits:
        sp_dir = uta_dir / sp
        if not sp_dir.exists():
            continue
        frames = []
        for cls_name, gt_val in [("active", 0), ("fatigue", 1)]:
            cls_dir = sp_dir / cls_name
            if not cls_dir.exists():
                continue
            imgs = sorted([p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
            frames.extend((idx, p, gt_val) for idx, p in enumerate(imgs))

        if max_videos:
            act = [f for f in frames if f[2] == 0]
            fat = [f for f in frames if f[2] == 1]
            per_cls = max(25, max_videos * 25)
            frames = act[:per_cls] + fat[:per_cls]

        units.append({
            "kind": "static_images",
            "unit_id": f"UTA_{sp}",
            "split": sp,
            "frames": frames,
        })

    return "static_images", units


def create_unit_components(cfg, running_mode="VIDEO", crop_mode="square"):
    """Instantiate fresh per-unit detectors with 1-frame MediaPipe warmup outside timing."""
    face_detector = FaceDetector(running_mode=running_mode)
    # Warm up MediaPipe delegate before timing starts so P95 is not polluted by init overhead
    dummy = np.zeros((240, 320, 3), dtype=np.uint8)
    face_detector.detect(dummy, timestamp_ms=0 if running_mode == "VIDEO" else None)

    eye_detector = EyeDetector(padding=15, crop_mode=crop_mode)
    head_pose = HeadPoseEstimator(nod_pitch_thresh=DEFAULT_NOD_PITCH, nod_duration_thresh=1.2)
    occlusion_detector = OcclusionDetector()
    calibrator = (
        CalibrationManager(
            calibration_duration=CALIBRATION_DURATION_SEC,
            min_samples=30,
            default_ear_thresh=FIXED_EAR_THRESH,
            default_mar_thresh=FIXED_MAR_THRESH,
            verbose=False,
        )
        if cfg.use_calibration
        else None
    )
    drowsiness_detector = (
        DrowsinessDetector(
            eye_closed_threshold=2.0,
            yawning_threshold=3.0,
            nod_threshold=1.2,
            drowsiness_duration=1.5,
        )
        if cfg.use_temporal_state_machine
        else None
    )
    return face_detector, eye_detector, head_pose, occlusion_detector, calibrator, drowsiness_detector


def process_single_frame(
    frame,
    cfg,
    eye_inference,
    face_detector,
    eye_detector,
    head_pose,
    occlusion_detector,
    calibrator,
    drowsiness_detector,
    now_sec=None,
    timestamp_ms=None,
    temporal_stream=True,
    fusion_mode="avg_soft",
):
    """
    Execute one frame strictly according to `cfg` without confounding flags.
    Returns (end_to_end_ms, telemetry_dict).
    """
    # Zero cross-image leakage in independent static_images mode
    if not temporal_stream:
        occlusion_detector.history.clear()
        head_pose.nod_start_time = None

    t0 = time.perf_counter()

    result = face_detector.detect(frame, timestamp_ms=timestamp_ms)
    if result is None or len(result.face_landmarks) == 0:
        compute_ms = (time.perf_counter() - t0) * 1000.0
        return compute_ms, {
            "face_detected": False,
            "cnn_invoked": False,
            "geom_early_exit": False,
            "occlusion_skip": False,
            "invalid_crop_skip": False,
            "is_occluded": False,
            "pred_drowsy": 0,
            "avg_ear": None,
            "pitch": None,
            "ear_thresh": FIXED_EAR_THRESH,
        }

    face_landmark = result.face_landmarks[0]
    frame_h, frame_w = frame.shape[:2]

    # Head Pose estimation ONLY when needed by Calibration, Pitch Comp, Occlusion Fallback, or Temporal Nodding
    need_head_pose = (
        cfg.use_calibration
        or cfg.use_pitch_comp
        or cfg.use_occlusion_fallback
        or cfg.use_temporal_state_machine
    )
    pitch = 0.0
    yaw = 0.0
    is_nodding = False
    nod_duration = 0.0
    if need_head_pose:
        pose_data = head_pose.estimate_pose(face_landmark, frame_w, frame_h)
        pitch = pose_data["pitch"]
        yaw = pose_data["yaw"]

    # Geometric features
    _, _, avg_ear = calculate_ear(face_landmark, frame_w, frame_h)
    eye_data = eye_detector.detect(frame, face_landmark)
    left_eye = eye_data["left_eye"]
    right_eye = eye_data["right_eye"]
    mar = calculate_mar(face_landmark, frame_w, frame_h)

    # E / F / G: Occlusion detection (facial-skin luminance normalized)
    is_occluded = False
    face_skin_lum = OcclusionDetector.sample_facial_skin_luminance(frame, face_landmark)
    if cfg.use_occlusion_fallback:
        if temporal_stream:
            occ_data = occlusion_detector.detect(left_eye, right_eye, face_skin_luminance=face_skin_lum)
            is_occluded = occ_data["is_occluded"]
        else:
            # Independent single-frame bilateral photometric check (no rolling history across strangers)
            if left_eye is not None and left_eye.size > 0 and right_eye is not None and right_eye.size > 0:
                l_sc = occlusion_detector._analyze_eye_crop(left_eye)
                r_sc = occlusion_detector._analyze_eye_crop(right_eye)
                is_occluded = ((l_sc + r_sc) / 2.0 >= 0.50) and (l_sc >= 0.40) and (r_sc >= 0.40)
                if is_occluded and face_skin_lum is not None and face_skin_lum > 15.0:
                    lg = cv2.cvtColor(left_eye, cv2.COLOR_BGR2GRAY) if len(left_eye.shape) == 3 else left_eye
                    rg = cv2.cvtColor(right_eye, cv2.COLOR_BGR2GRAY) if len(right_eye.shape) == 3 else right_eye
                    eye_mean = 0.5 * (float(np.mean(lg)) + float(np.mean(rg)))
                    if (eye_mean / max(1.0, float(face_skin_lum))) >= occlusion_detector.max_eye_face_ratio:
                        is_occluded = False

    # C / D / E / F / G: Personalized 5s Calibration & optionally solvePnP Pitch Compensation
    if calibrator is not None:
        if temporal_stream and not is_occluded:
            calibrator.update(avg_ear, mar, pitch, yaw, current_time=now_sec)
        ear_thresh, mar_thresh = calibrator.get_dynamic_thresholds(
            pitch=pitch if cfg.use_pitch_comp else calibrator.baseline_pitch
        )
        rel_pitch = calibrator.get_relative_pitch(pitch)
    else:
        ear_thresh, mar_thresh = FIXED_EAR_THRESH, FIXED_MAR_THRESH
        rel_pitch = pitch

    yawning = is_yawning(mar, threshold=mar_thresh)

    # Cascaded Eye Inference
    cnn_invoked = False
    geom_early_exit = False
    occlusion_skip = False
    invalid_crop_skip = False
    left_eye_closed = False
    right_eye_closed = False
    left_prob = 0.0
    right_prob = 0.0

    if is_occluded:
        occlusion_skip = True
    elif cfg.early_exit and avg_ear > ear_thresh:
        geom_early_exit = True
    else:
        if left_eye is not None and left_eye.size > 0 and right_eye is not None and right_eye.size > 0:
            (left_label, _, left_prob), (right_label, _, right_prob) = eye_inference.predict_pair(left_eye, right_eye)
            cnn_invoked = True
            left_eye_closed = left_label == "Sleepy"
            right_eye_closed = right_label == "Sleepy"
        else:
            invalid_crop_skip = True
            left_eye_closed = avg_ear <= ear_thresh
            right_eye_closed = avg_ear <= ear_thresh
            left_prob = 1.0 if left_eye_closed else 0.0
            right_prob = left_prob

    # Head-nodding evaluation:
    # - In F/G (Temporal State Machine): tracked continuously via HeadPoseEstimator duration
    # - In E (Frame-level Occlusion Fallback): active when eyes are occluded
    if cfg.use_temporal_state_machine and temporal_stream:
        is_nodding, nod_duration = head_pose.detect_nod(rel_pitch, current_time=now_sec)
        drowsy_res = drowsiness_detector.update(
            left_eye_closed=left_eye_closed,
            right_eye_closed=right_eye_closed,
            yawning=yawning,
            is_occluded=is_occluded,
            is_nodding=is_nodding,
            nod_duration=nod_duration,
            current_time=now_sec,
            left_eye_prob=left_prob if fusion_mode == "avg_soft" else None,
            right_eye_prob=right_prob if fusion_mode == "avg_soft" else None,
        )
        pred_drowsy = 1 if drowsy_res["status"] == "Drowsy" else 0
    else:
        nod_frame_cue = (is_occluded and (rel_pitch < DEFAULT_NOD_PITCH)) if cfg.use_occlusion_fallback else False
        if fusion_mode == "avg_soft":
            eyes_closed_frame = ((left_prob + right_prob) / 2.0 >= 0.50) and (min(left_prob, right_prob) >= 0.25)
        else:
            eyes_closed_frame = left_eye_closed and right_eye_closed
        pred_drowsy = int(
            (not is_occluded and eyes_closed_frame)
            or yawning
            or nod_frame_cue
        )

    compute_ms = (time.perf_counter() - t0) * 1000.0
    return compute_ms, {
        "face_detected": True,
        "cnn_invoked": cnn_invoked,
        "geom_early_exit": geom_early_exit,
        "occlusion_skip": occlusion_skip,
        "invalid_crop_skip": invalid_crop_skip,
        "is_occluded": is_occluded,
        "pred_drowsy": pred_drowsy,
        "avg_ear": float(avg_ear),
        "mar": float(mar),
        "prob_pair": float(0.5 * (left_prob + right_prob)),
        "pitch": float(pitch) if need_head_pose else None,
        "ear_thresh": float(ear_thresh),
    }


def evaluate_unit(unit, cfg, eye_inference, process_handle, max_seconds=None, crop_mode="square", fusion_mode="avg_soft"):
    """Evaluate a single unit and separate post-warmup scored samples from calibration."""
    kind = unit["kind"]
    temporal_stream = kind in ("video", "image_sequence")
    running_mode = "VIDEO" if temporal_stream else "IMAGE"

    face_detector, eye_detector, head_pose, occlusion_detector, calibrator, drowsiness_detector = (
        create_unit_components(cfg, running_mode=running_mode, crop_mode=crop_mode)
    )

    latencies_ms = []
    cpu_samples = []
    peak_ram_mb = process_handle.memory_info().rss / (1024 ** 2)
    process_handle.cpu_percent(interval=None)

    faces_detected = 0
    cnn_invocations = 0
    geom_early_exits = 0
    occlusion_skips = 0
    invalid_crop_skips = 0
    occluded_frames = 0

    scored_y_true = []
    scored_y_pred = []
    scored_ear = []
    scored_mar = []
    scored_prob = []
    scored_timestamps = []
    scored_pose_ear_rows = []
    warmup_excluded = 0

    frame_deltas_sec = []
    prev_now_sec = None
    last_ts_ms = 0  # warmup uses 0, real frames start >= 1
    total_frames = 0
    duration_sec = 0.0

    # Whether to drop [0..CALIBRATION_DURATION_SEC] warmup frames from scoring across all configs
    exclude_warmup = temporal_stream and (max_seconds is None or max_seconds > CALIBRATION_DURATION_SEC)

    try:
        if kind == "video":
            cap = cv2.VideoCapture(str(unit["path"]))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                now_sec = frame_idx / fps
                if max_seconds is not None and now_sec > max_seconds:
                    break
                ts_ms = max(last_ts_ms + 1, int(round(now_sec * 1000.0)) + 1)
                last_ts_ms = ts_ms
                if prev_now_sec is not None:
                    frame_deltas_sec.append(now_sec - prev_now_sec)
                prev_now_sec = now_sec
                frame_idx += 1
                total_frames += 1
                duration_sec = now_sec

                ms, info = process_single_frame(
                    frame,
                    cfg,
                    eye_inference,
                    face_detector,
                    eye_detector,
                    head_pose,
                    occlusion_detector,
                    calibrator,
                    drowsiness_detector,
                    now_sec=now_sec,
                    timestamp_ms=ts_ms,
                    temporal_stream=True,
                    fusion_mode=fusion_mode,
                )
                latencies_ms.append(ms)
                if info["face_detected"]:
                    faces_detected += 1
                if info["cnn_invoked"]:
                    cnn_invocations += 1
                if info["geom_early_exit"]:
                    geom_early_exits += 1
                if info["occlusion_skip"]:
                    occlusion_skips += 1
                if info["invalid_crop_skip"]:
                    invalid_crop_skips += 1
                if info["is_occluded"]:
                    occluded_frames += 1

                gt = unit.get("clip_label", -1)
                if gt in (0, 1):
                    if exclude_warmup and now_sec <= CALIBRATION_DURATION_SEC:
                        warmup_excluded += 1
                    else:
                        scored_y_true.append(gt)
                        scored_y_pred.append(info["pred_drowsy"])
                        scored_ear.append(info["avg_ear"])
                        scored_mar.append(info.get("mar"))
                        scored_prob.append(info.get("prob_pair"))
                        scored_timestamps.append(now_sec)
                        if info["face_detected"] and info["pitch"] is not None:
                            scored_pose_ear_rows.append((gt, info["pitch"], info["avg_ear"], info["ear_thresh"]))

                if total_frames % 30 == 0:
                    cpu_samples.append(process_handle.cpu_percent(interval=None))
                    peak_ram_mb = max(peak_ram_mb, process_handle.memory_info().rss / (1024 ** 2))
            cap.release()

        else:
            frames_list = unit["frames"]
            fps = unit.get("fps", 30.0)
            start_fn = frames_list[0][0] if frames_list else 0
            for frame_num, img_path, gt in frames_list:
                if temporal_stream:
                    now_sec = (frame_num - start_fn) / fps
                    if max_seconds is not None and now_sec > max_seconds:
                        break
                    ts_ms = max(last_ts_ms + 1, int(round(now_sec * 1000.0)) + 1)
                    last_ts_ms = ts_ms
                    if prev_now_sec is not None:
                        frame_deltas_sec.append(now_sec - prev_now_sec)
                    prev_now_sec = now_sec
                    duration_sec = now_sec
                else:
                    now_sec = None
                    ts_ms = None

                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue
                total_frames += 1

                ms, info = process_single_frame(
                    frame,
                    cfg,
                    eye_inference,
                    face_detector,
                    eye_detector,
                    head_pose,
                    occlusion_detector,
                    calibrator,
                    drowsiness_detector,
                    now_sec=now_sec,
                    timestamp_ms=ts_ms,
                    temporal_stream=temporal_stream,
                    fusion_mode=fusion_mode,
                )
                latencies_ms.append(ms)
                if info["face_detected"]:
                    faces_detected += 1
                if info["cnn_invoked"]:
                    cnn_invocations += 1
                if info["geom_early_exit"]:
                    geom_early_exits += 1
                if info["occlusion_skip"]:
                    occlusion_skips += 1
                if info["invalid_crop_skip"]:
                    invalid_crop_skips += 1
                if info["is_occluded"]:
                    occluded_frames += 1

                if gt in (0, 1):
                    if exclude_warmup and now_sec is not None and now_sec <= CALIBRATION_DURATION_SEC:
                        warmup_excluded += 1
                    else:
                        scored_y_true.append(gt)
                        scored_y_pred.append(info["pred_drowsy"])
                        scored_ear.append(info["avg_ear"])
                        scored_mar.append(info.get("mar"))
                        scored_prob.append(info.get("prob_pair"))
                        if temporal_stream:
                            scored_timestamps.append(now_sec)
                        if info["face_detected"] and info["pitch"] is not None:
                            scored_pose_ear_rows.append((gt, info["pitch"], info["avg_ear"], info["ear_thresh"]))

                if total_frames % 30 == 0:
                    cpu_samples.append(process_handle.cpu_percent(interval=None))
                    peak_ram_mb = max(peak_ram_mb, process_handle.memory_info().rss / (1024 ** 2))
    finally:
        face_detector.close()

    cpu_samples.append(process_handle.cpu_percent(interval=None))
    peak_ram_mb = max(peak_ram_mb, process_handle.memory_info().rss / (1024 ** 2))

    # Strict accounting identity invariant
    total_accounted = cnn_invocations + geom_early_exits + occlusion_skips + invalid_crop_skips
    assert total_accounted == faces_detected, (
        f"CNN accounting mismatch in {unit['unit_id']} cfg {cfg.key}: "
        f"{total_accounted} != {faces_detected}"
    )

    max_gap_sec = float(max(frame_deltas_sec)) if frame_deltas_sec else 0.0
    median_dt_sec = float(np.median(frame_deltas_sec)) if frame_deltas_sec else 0.0
    is_continuous_video = (kind == "video") and (max_gap_sec <= 0.15)

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    fps_sustained = (1000.0 / avg_ms) if avg_ms > 0 else 0.0

    denom = faces_detected if faces_detected > 0 else total_frames
    cnn_rate = (100.0 * cnn_invocations / denom) if denom > 0 else 0.0
    geom_skip_rate = (100.0 * geom_early_exits / denom) if denom > 0 else 0.0
    occ_skip_rate = (100.0 * occlusion_skips / denom) if denom > 0 else 0.0
    total_skip_rate = (100.0 * (geom_early_exits + occlusion_skips) / denom) if denom > 0 else 0.0

    cls_m = compute_binary_metrics(scored_y_true, scored_y_pred)
    temp_m = compute_temporal_event_metrics(
        scored_timestamps,
        scored_y_true,
        scored_y_pred,
        is_continuous=is_continuous_video,
    )

    return {
        "unit_id": unit["unit_id"],
        "kind": kind,
        "glasses_cond": unit.get("glasses_cond", "n/a"),
        "scenario": unit.get("scenario", unit.get("split", "n/a")),
        "calib_window_has_drowsy": unit.get("calib_window_has_drowsy", "n/a"),
        "config": cfg.key,
        "config_name": cfg.name,
        "runtime_backend": "TFLite-XNNPACK" if cfg.prefer_tflite else "Keras",
        "is_continuous_video": is_continuous_video,
        "total_frames": total_frames,
        "warmup_frames_excluded": warmup_excluded,
        "scored_frames": cls_m["n"],
        "faces_detected": faces_detected,
        "duration_sec": round(duration_sec, 2) if temporal_stream else "",
        "median_dt_ms": round(median_dt_sec * 1000.0, 1) if temporal_stream else "",
        "max_gap_sec": round(max_gap_sec, 3) if temporal_stream else "",
        "calibrated": calibrator.is_calibrated if calibrator else False,
        "calib_samples_accepted": len(calibrator.ear_samples) if calibrator else 0,
        "calib_base_ear_thresh": round(calibrator.base_ear_thresh, 4) if (calibrator and calibrator.is_calibrated) else "",
        "cnn_invocations": cnn_invocations,
        "geom_early_exits": geom_early_exits,
        "occlusion_skips": occlusion_skips,
        "cnn_invocation_rate_pct": round(cnn_rate, 2),
        "geom_skip_rate_pct": round(geom_skip_rate, 2),
        "occlusion_skip_rate_pct": round(occ_skip_rate, 2),
        "total_cnn_skip_rate_pct": round(total_skip_rate, 2),
        "occlusion_trigger_rate_pct": round((100.0 * occluded_frames / denom) if denom else 0.0, 2),
        "avg_latency_ms": round(avg_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "sustained_fps": round(fps_sustained, 2),
        "avg_cpu_pct": round(float(np.mean(cpu_samples)) if cpu_samples else 0.0, 1),
        "peak_ram_mb": round(peak_ram_mb, 1),
        "tp": cls_m["tp"],
        "fp": cls_m["fp"],
        "tn": cls_m["tn"],
        "fn": cls_m["fn"],
        "precision_pct": round(cls_m["precision"] * 100.0, 2),
        "recall_pct": round(cls_m["recall"] * 100.0, 2),
        "f1_pct": round(cls_m["f1"] * 100.0, 2),
        "accuracy_pct": round(cls_m["accuracy"] * 100.0, 2),
        "fpr_pct": round(cls_m["fpr"] * 100.0, 2),
        "false_alarms_per_hr": temp_m["false_alarms_per_hr"],
        "mean_detection_delay_sec": temp_m["mean_detection_delay_sec"],
        "event_recall_pct": temp_m["event_recall_pct"],
        "_raw_latencies": latencies_ms,
        "_y_true": scored_y_true,
        "_y_pred": scored_y_pred,
        "_scored_ear": scored_ear,
        "_scored_mar": scored_mar,
        "_scored_prob": scored_prob,
        "_temp_meta": temp_m,
        "_pose_ear_rows": scored_pose_ear_rows,
    }


def compute_pose_stability_breakdown(pose_ear_rows):
    """Analyze EAR stability and alert-frame false geometric trigger rate across head pitch bins."""
    bins = [
        ("pitch < -15 deg", lambda p: p < -15.0),
        ("-15 <= pitch < -5 deg", lambda p: -15.0 <= p < -5.0),
        ("-5 <= pitch < 5 deg (neutral)", lambda p: -5.0 <= p < 5.0),
        ("pitch >= 5 deg", lambda p: p >= 5.0),
    ]
    alert_rows = [row for row in pose_ear_rows if row[0] == 0]
    out = []
    for label, pred_fn in bins:
        sub = [row for row in alert_rows if pred_fn(row[1])]
        if not sub:
            out.append({"bin": label, "alert_samples": 0, "ear_mean": None, "ear_std": None, "geom_below_thresh_pct": None})
            continue
        ears = [r[2] for r in sub]
        triggers = sum(1 for r in sub if r[2] <= r[3])
        out.append({
            "bin": label,
            "alert_samples": len(sub),
            "ear_mean": round(float(np.mean(ears)), 4),
            "ear_std": round(float(np.std(ears)), 4),
            "geom_below_thresh_pct": round(100.0 * triggers / len(sub), 2),
        })
    return out


def aggregate_dataset_config(dataset_name, cfg, unit_results, isolated_mem):
    """Aggregate per-unit metrics cleanly without mixing incompatible regimes."""
    all_lat = [ms for r in unit_results for ms in r["_raw_latencies"]]
    all_yt = [v for r in unit_results for v in r["_y_true"]]
    all_yp = [v for r in unit_results for v in r["_y_pred"]]
    all_ears = [v for r in unit_results for v in r["_scored_ear"]]
    all_mars = [v for r in unit_results for v in r["_scored_mar"]]
    all_probs = [v for r in unit_results for v in r["_scored_prob"]]
    all_pose_rows = [row for r in unit_results for row in r["_pose_ear_rows"]]

    total_frames = sum(r["total_frames"] for r in unit_results)
    scored_frames = sum(r["scored_frames"] for r in unit_results)
    faces_detected = sum(r["faces_detected"] for r in unit_results)
    cnn_invocations = sum(r["cnn_invocations"] for r in unit_results)
    geom_exits = sum(r["geom_early_exits"] for r in unit_results)
    occ_skips = sum(r["occlusion_skips"] for r in unit_results)
    denom = faces_detected if faces_detected > 0 else total_frames

    avg_ms = float(np.mean(all_lat)) if all_lat else 0.0
    p50_ms = float(np.percentile(all_lat, 50)) if all_lat else 0.0
    p95_ms = float(np.percentile(all_lat, 95)) if all_lat else 0.0
    fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0

    cls_m = compute_binary_metrics(all_yt, all_yp)

    # Aggregate temporal event metrics ONLY if all units in aggregate are continuous videos
    all_continuous = bool(unit_results) and all(r["is_continuous_video"] for r in unit_results)
    if all_continuous:
        tot_fa = sum(r["_temp_meta"]["false_alarm_events"] for r in unit_results)
        tot_alert_hr = sum(r["_temp_meta"]["alert_hours"] for r in unit_results)
        tot_gt_ev = sum(r["_temp_meta"]["gt_events"] for r in unit_results)
        tot_det_ev = sum(r["_temp_meta"]["detected_events"] for r in unit_results)
        all_delays = [d for r in unit_results for d in r["_temp_meta"]["delays_sec"]]
        fa_hr = round(tot_fa / tot_alert_hr, 2) if tot_alert_hr > 0 else "N/A"
        ev_rec = round(100.0 * tot_det_ev / tot_gt_ev, 2) if tot_gt_ev > 0 else "N/A"
        mean_delay = round(float(np.mean(all_delays)), 3) if all_delays else "N/A"
    else:
        fa_hr = "N/A"
        ev_rec = "N/A"
        mean_delay = "N/A"

    # Occlusion breakdown (strictly distinguish clear prescription glasses vs actual dark sunglasses)
    glasses_rows = [r for r in unit_results if r["glasses_cond"] == "glasses"]
    sunglasses_rows = [r for r in unit_results if r["glasses_cond"] == "sunglasses"]
    clear_glasses_fpr = (
        round(float(np.mean([r["occlusion_trigger_rate_pct"] for r in glasses_rows])), 2)
        if glasses_rows
        else "N/A"
    )
    fallback_activation_rate = (
        round(float(np.mean([r["occlusion_trigger_rate_pct"] for r in unit_results])), 2)
        if cfg.use_occlusion_fallback and unit_results
        else 0.0
    )

    occ_prec = "N/A (0 dark-sunglasses GT)"
    occ_rec = "N/A (0 dark-sunglasses GT)"
    if sunglasses_rows:
        # Only populated if true sunglasses ground-truth videos are provided
        occ_rates = [r["occlusion_trigger_rate_pct"] for r in sunglasses_rows]
        occ_rec = round(float(np.mean(occ_rates)), 2)
        occ_prec = "See confusion check"

    eval_level = (
        "Temporal Event"
        if (all_continuous and cfg.use_temporal_state_machine)
        else ("Sequence Frame-Level" if unit_results and unit_results[0]["kind"] == "image_sequence" else "Static Frame-Level")
    )

    rt_key = "tflite" if cfg.prefer_tflite else "keras"
    iso_peak = isolated_mem.get(rt_key, {}).get("peak_wset_mb", "N/A")

    calibrated_count = sum(1 for r in unit_results if r["calibrated"])

    return {
        "dataset": dataset_name,
        "mode": unit_results[0]["kind"] if unit_results else "empty",
        "eval_level": eval_level,
        "config": cfg.key,
        "config_name": cfg.name,
        "runtime_backend": "TFLite-XNNPACK" if cfg.prefer_tflite else "Keras",
        "units_evaluated": len(unit_results),
        "calibrated_units": f"{calibrated_count}/{len(unit_results)}",
        "total_frames": total_frames,
        "scored_frames": scored_frames,
        "faces_detected": faces_detected,
        "cnn_invocation_rate_pct": round((100.0 * cnn_invocations / denom) if denom else 0.0, 2),
        "geom_early_exit_pct": round((100.0 * geom_exits / denom) if denom else 0.0, 2),
        "occlusion_skip_pct": round((100.0 * occ_skips / denom) if denom else 0.0, 2),
        "total_cnn_skip_rate_pct": round((100.0 * (geom_exits + occ_skips) / denom) if denom else 0.0, 2),
        "avg_latency_ms": round(avg_ms, 2),
        "p50_latency_ms": round(p50_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "sustained_fps": round(fps, 2),
        "isolated_runtime_peak_ram_mb": iso_peak,
        "tp": cls_m["tp"],
        "fp": cls_m["fp"],
        "tn": cls_m["tn"],
        "fn": cls_m["fn"],
        "precision_pct": round(cls_m["precision"] * 100.0, 2),
        "recall_pct": round(cls_m["recall"] * 100.0, 2),
        "f1_pct": round(cls_m["f1"] * 100.0, 2),
        "accuracy_pct": round(cls_m["accuracy"] * 100.0, 2),
        "fpr_pct": round(cls_m["fpr"] * 100.0, 2),
        "false_alarms_per_hr": fa_hr,
        "mean_detection_delay_sec": mean_delay,
        "event_recall_pct": ev_rec,
        "fallback_activation_rate_pct": fallback_activation_rate,
        "clear_glasses_false_occ_pct": clear_glasses_fpr if cfg.use_occlusion_fallback else ("0.0" if glasses_rows else "N/A"),
        "occlusion_precision": occ_prec,
        "occlusion_recall": occ_rec,
        "_pose_stability": compute_pose_stability_breakdown(all_pose_rows) if all_pose_rows else [],
        "_raw_payload": {
            "y_true": all_yt,
            "y_pred": all_yp,
            "ear": [round(float(x), 4) if x is not None else None for x in all_ears],
            "mar": [round(float(x), 4) if x is not None else None for x in all_mars],
            "prob_pair": [round(float(x), 4) if x is not None else None for x in all_probs],
            "latencies_ms": [round(float(x), 2) for x in all_lat],
        },
    }


def evaluate_mrl_standalone(max_per_split_cls=None):
    """Evaluate CNN (Keras vs TFLite) directly on MRL Eye Dataset data/test crops."""
    awake_files = sorted((PROJECT_ROOT / "data" / "test" / "awake").glob("*.png"))
    sleepy_files = sorted((PROJECT_ROOT / "data" / "test" / "sleepy").glob("*.png"))
    if max_per_split_cls:
        awake_files = awake_files[:max_per_split_cls]
        sleepy_files = sleepy_files[:max_per_split_cls]

    samples = [(p, 0) for p in awake_files] + [(p, 1) for p in sleepy_files]
    if not samples:
        return {"available": False}

    results = {}
    for prefer_tflite, label in [(True, "TFLite-XNNPACK"), (False, "Keras")]:
        inf = EyeInference(prefer_tflite=prefer_tflite)
        y_true, y_pred = [], []
        g1_yt, g1_yp = [], []
        g0_yt, g0_yp = [], []
        latencies = []

        if len(samples) > 1000:
            # Measure single-eye unbatched latency cleanly on first 300 stratified crops
            bench_idx = list(range(min(150, len(awake_files)))) + list(range(len(awake_files), min(len(awake_files) + 150, len(samples))))
            for bi in bench_idx:
                bimg = cv2.imread(str(samples[bi][0]))
                if bimg is None:
                    continue
                t0 = time.perf_counter()
                inf.predict(bimg)
                latencies.append((time.perf_counter() - t0) * 1000.0)

            # Evaluate full-dataset classification accuracy in fast deterministic batches
            if not prefer_tflite:
                chunk_sz = 2048
                for start in range(0, len(samples), chunk_sz):
                    chunk = samples[start : start + chunk_sz]
                    imgs, gts, paths = [], [], []
                    for p, gt in chunk:
                        im = cv2.imread(str(p))
                        if im is None:
                            continue
                        rgb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), inf.image_size).astype(np.float32)
                        imgs.append(rgb); gts.append(gt); paths.append(p)
                    if imgs:
                        probs = inf.model.predict(np.stack(imgs, axis=0), batch_size=64, verbose=0).ravel()
                        for gt, p, prob in zip(gts, paths, probs):
                            yp = 1 if float(prob) >= 0.5 else 0
                            y_true.append(gt); y_pred.append(yp)
                            parts = p.stem.split("_")
                            if len(parts) >= 8:
                                (g1_yt if parts[3] == "1" else g0_yt).append(gt)
                                (g1_yp if parts[3] == "1" else g0_yp).append(yp)
                    print(f"    [MRL Keras] {min(start + chunk_sz, len(samples))}/{len(samples)}...")
            else:
                batch_sz = 64
                fast_interp = tf.lite.Interpreter(
                    model_path=str(inf.model_path),
                    num_threads=min(16, os.cpu_count() or 8),
                )
                in_idx = fast_interp.get_input_details()[0]["index"]
                out_idx = fast_interp.get_output_details()[0]["index"]
                last_b_shape = None
                for start in range(0, len(samples), batch_sz):
                    chunk = samples[start : start + batch_sz]
                    imgs, gts, paths = [], [], []
                    for p, gt in chunk:
                        im = cv2.imread(str(p))
                        if im is None:
                            continue
                        rgb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), inf.image_size).astype(np.float32)
                        imgs.append(rgb); gts.append(gt); paths.append(p)
                    if imgs:
                        batch_arr = np.stack(imgs, axis=0)
                        b_shape = list(batch_arr.shape)
                        if b_shape != last_b_shape:
                            fast_interp.resize_tensor_input(in_idx, b_shape)
                            fast_interp.allocate_tensors()
                            last_b_shape = b_shape
                        fast_interp.set_tensor(in_idx, batch_arr)
                        fast_interp.invoke()
                        probs = fast_interp.get_tensor(out_idx).ravel()
                        for gt, p, prob in zip(gts, paths, probs):
                            yp = 1 if float(prob) >= 0.5 else 0
                            y_true.append(gt); y_pred.append(yp)
                            parts = p.stem.split("_")
                            if len(parts) >= 8:
                                (g1_yt if parts[3] == "1" else g0_yt).append(gt)
                                (g1_yp if parts[3] == "1" else g0_yp).append(yp)
                    if (start // batch_sz) % 50 == 0 or (start + batch_sz >= len(samples)):
                        print(f"    [MRL TFLite] {min(start + batch_sz, len(samples))}/{len(samples)}...")
        else:
            for p, gt in samples:
                img = cv2.imread(str(p))
                if img is None:
                    continue
                t0 = time.perf_counter()
                pred_lbl, _, _ = inf.predict(img)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                yp = 1 if pred_lbl == "Sleepy" else 0
                y_true.append(gt)
                y_pred.append(yp)
                parts = p.stem.split("_")
                if len(parts) >= 8:
                    if parts[3] == "1":
                        g1_yt.append(gt); g1_yp.append(yp)
                    else:
                        g0_yt.append(gt); g0_yp.append(yp)

        del inf
        tf.keras.backend.clear_session()
        gc.collect()

        m_all = compute_binary_metrics(y_true, y_pred)
        m_g1 = compute_binary_metrics(g1_yt, g1_yp)
        m_g0 = compute_binary_metrics(g0_yt, g0_yp)
        results[label] = {
            "samples": m_all["n"],
            "accuracy_pct": round(m_all["accuracy"] * 100.0, 2),
            "precision_pct": round(m_all["precision"] * 100.0, 2),
            "recall_pct": round(m_all["recall"] * 100.0, 2),
            "f1_pct": round(m_all["f1"] * 100.0, 2),
            "fpr_pct": round(m_all["fpr"] * 100.0, 2),
            "tp": m_all["tp"],
            "fp": m_all["fp"],
            "tn": m_all["tn"],
            "fn": m_all["fn"],
            "avg_single_eye_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
            "p95_single_eye_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
            "clear_glasses_accuracy_pct": round(m_g1["accuracy"] * 100.0, 2) if m_g1["n"] else "N/A",
            "clear_glasses_n": m_g1["n"],
            "noglasses_accuracy_pct": round(m_g0["accuracy"] * 100.0, 2) if m_g0["n"] else "N/A",
            "noglasses_n": m_g0["n"],
        }

    return {
        "available": True,
        "subject_independent": False,
        "warning": "MRL data/train, val, and test share all 37 subjects (within-subject random split).",
        "backends": results,
    }


def export_csv(filepath, rows):
    """Write flat dictionaries (omitting private _ keys) to CSV."""
    if not rows:
        return
    fieldnames = [k for k in rows[0].keys() if not k.startswith("_")]
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


UNRESOLVED_LIMITATIONS = [
    "No continuous full-length driving videos (.mp4/.avi) with frame-level event onset/offset timestamps exist locally for NTHU-DDD or UTA-RLDD; temporal metrics (False Alarms/hour, Detection Delay, Drowsiness Event Recall) MUST be marked N/A until continuous video datasets are acquired.",
    "Extracted NTHU-DDD .jpg files are subsampled keyframes with frame-index gaps of 1 to 32 frames (max 1.067 s at 30 FPS), which breaks continuous multi-second persistence timers and prevents true temporal state-machine benchmarking.",
    "Zero dark-sunglasses ground-truth samples exist in local MRL, NTHU-DDD, or UTA-RLDD subsets (NTHU-DDD 'glasses' contains clear prescription eyeglasses only). Consequently, Occlusion Detection Precision/Recall and Occluded Drowsiness Recall cannot yet be reported empirically.",
    "MRL Eye Dataset train/val/test folders share all 37 subjects (random image-level split); CNN test accuracy measures within-subject generalization rather than unseen-driver generalization.",
    "YawDD is absent locally, limiting dedicated oral/yawning temporal validation.",
    "UTA-RLDD on disk consists of static unordered images overlapping filename batches across splits; personalized 5-second calibration (C) and temporal persistence (F/G) cannot execute on static frames.",
]


def export_markdown_report(
    filepath,
    summary_rows,
    specs,
    label_check,
    dataset_report_md,
    isolated_mem,
    mrl_eval,
    is_sanity,
):
    """Export complete Markdown results, IEEE LaTeX table, component breakdown, and limitations."""
    banner = (
        "> [!WARNING]\n> **PRELIMINARY SANITY EVALUATION ONLY:** Subset limits (`--max-videos` / `--max-seconds` / sample cap) were active. Do not cite these subset counts as final paper numbers.\n"
        if is_sanity
        else ""
    )

    lines = [
        "# Driver Drowsiness Detection — Audited Ablation & Dataset Validation Report",
        "",
        banner,
        "## 1. Hardware, Runtime & Label Verification",
        f"- **OS:** {specs['os']}",
        f"- **CPU:** {specs['cpu_model']} ({specs['physical_cores']} physical / {specs['logical_cores']} logical cores)",
        f"- **RAM:** {specs['total_ram_gb']} GB | Isolated Process Peak Working Set -> Keras: `{isolated_mem.get('keras', {}).get('peak_wset_mb', 'N/A')} MB`, TFLite: `{isolated_mem.get('tflite', {}).get('peak_wset_mb', 'N/A')} MB`",
        f"- **Software Stack:** Python {specs['python_version']}, TensorFlow {specs['tensorflow_version']}, OpenCV {specs['opencv_version']}, MediaPipe {specs['mediapipe_version']}, NumPy {specs['numpy_version']}",
        f"- **CPU Enforcement:** `CUDA_VISIBLE_DEVICES={specs['cuda_visible_devices']}`",
        f"- **MRL Label Mapping Check:** `verified={label_check['verified']}` (`Awake={label_check.get('awake_accuracy')}`, `Sleepy={label_check.get('sleepy_accuracy')}`)",
        "- **Latency Timing Boundary:** `time.perf_counter()` wraps MediaPipe detection -> geometric extraction -> pose/occlusion -> CNN (if invoked) -> decision logic per frame, excluding disk I/O (`cv2.imread`/`cap.read`), HUD rendering, and a 1-frame MediaPipe warmup.",
        "- **Warmup Leakage Guard:** For temporal/sequence clips > 5s, the `[0.0s, 5.0s]` unsupervised calibration window is excluded from test scoring across **all configs A–G** so every configuration is scored on identically indexed post-warmup samples.",
        "",
        "## 2. Configuration-Wise Ablation Results (Configs A - G)",
        "",
        "| Dataset (Level) | Config | Backend | Scored / Total | CNN (%) | Skip (%) | Avg (ms) | P95 (ms) | FPS | Prec (%) | Rec (%) | F1 (%) | FPR (%) | TP/FP/TN/FN | FA/hr | Delay (s) | EvRec (%) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        cm_str = f"{r['tp']}/{r['fp']}/{r['tn']}/{r['fn']}"
        lines.append(
            f"| {r['dataset']} ({r['eval_level']}) | {r['config']} | {r['runtime_backend']} | {r['scored_frames']}/{r['total_frames']} | "
            f"{r['cnn_invocation_rate_pct']} | {r['total_cnn_skip_rate_pct']} | "
            f"{r['avg_latency_ms']} | {r['p95_latency_ms']} | {r['sustained_fps']} | "
            f"{r['precision_pct']} | {r['recall_pct']} | {r['f1_pct']} | {r['fpr_pct']} | "
            f"{cm_str} | {r['false_alarms_per_hr']} | {r['mean_detection_delay_sec']} | {r['event_recall_pct']} |"
        )

    lines.extend([
        "",
        "### IEEE LaTeX Ablation Table",
        "",
        "```latex",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Stepwise Ablation Study (Configs A--G) Evaluated Under Fixed CPU Execution}",
        r"\label{tab:ablation_ag}",
        r"\begin{tabular}{lllrrrrrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Cfg} & \textbf{Runtime} & \textbf{N} & \textbf{CNN (\%)} & \textbf{Skip (\%)} & \textbf{Avg (ms)} & \textbf{P95 (ms)} & \textbf{FPS} & \textbf{Prec (\%)} & \textbf{Rec (\%)} & \textbf{F1 (\%)} \\",
        r"\midrule",
    ])
    for r in summary_rows:
        ds = r["dataset"].replace("_", r"\_")
        lines.append(
            f"{ds} & {r['config']} & {r['runtime_backend']} & {r['scored_frames']} & "
            f"{r['cnn_invocation_rate_pct']} & {r['total_cnn_skip_rate_pct']} & "
            f"{r['avg_latency_ms']} & {r['p95_latency_ms']} & {r['sustained_fps']} & "
            f"{r['precision_pct']} & {r['recall_pct']} & {r['f1_pct']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", "```", ""])

    # Component-specific section
    lines.extend(["## 3. Component-Specific Validation Metrics", ""])
    pose_rows_printed = False
    for r in summary_rows:
        if r["dataset"] == "NTHU-DDD" and r["config"] in ("B", "C", "D") and r.get("_pose_stability"):
            if not pose_rows_printed:
                lines.append("### 3.1 EAR Stability & Alert Geometric Trigger Rate vs. Head Pitch (NTHU-DDD `notdrowsy`)")
                lines.append("")
                pose_rows_printed = True
            lines.append(f"**{r['config_name']}** (`calibrated={r['calibrated_units']}`):")
            lines.append("")
            lines.append("| Pitch Bin | Alert Frames | EAR Mean | EAR Std | Geom EAR <= Thresh (%) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: |")
            for b in r["_pose_stability"]:
                lines.append(f"| {b['bin']} | {b['alert_samples']} | {b['ear_mean']} | {b['ear_std']} | {b['geom_below_thresh_pct']} |")
            lines.append("")

    # Occlusion summary
    occ_rows = [r for r in summary_rows if r["config"] in ("D", "E", "F", "G")]
    if occ_rows:
        lines.extend([
            "### 3.2 Occlusion Fallback & Clear-Glasses Specificity",
            "",
            "| Dataset | Config | Fallback Activation (%) | Clear-Glasses False Occlusion (%) | Occlusion Precision | Occlusion Recall |",
            "| :--- | :--- | ---: | ---: | :--- | :--- |",
        ])
        for r in occ_rows:
            lines.append(
                f"| {r['dataset']} | {r['config']} | {r['fallback_activation_rate_pct']} | "
                f"{r['clear_glasses_false_occ_pct']} | {r['occlusion_precision']} | {r['occlusion_recall']} |"
            )
        lines.append("")

    # MRL standalone CNN benchmark
    if mrl_eval and mrl_eval.get("available"):
        lines.extend([
            "### 3.3 MRL Eye Dataset Standalone CNN Benchmark (`data/test`)",
            f"> [!NOTE]\n> {mrl_eval['warning']}",
            "",
            "| Runtime | Samples | Acc (%) | Prec (%) | Rec (%) | F1 (%) | FPR (%) | Avg Eye Latency (ms) | Clear Glasses Acc (%) | No-Glasses Acc (%) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for bname, bm in mrl_eval["backends"].items():
            lines.append(
                f"| {bname} | {bm['samples']} | {bm['accuracy_pct']} | {bm['precision_pct']} | "
                f"{bm['recall_pct']} | {bm['f1_pct']} | {bm['fpr_pct']} | {bm['avg_single_eye_ms']} | "
                f"{bm['clear_glasses_accuracy_pct']} (n={bm['clear_glasses_n']}) | {bm['noglasses_accuracy_pct']} (n={bm['noglasses_n']}) |"
            )
        lines.append("")

    lines.append(dataset_report_md)
    lines.extend(["", "## 4. Unresolved Experimental Limitations", ""])
    for idx, item in enumerate(UNRESOLVED_LIMITATIONS, 1):
        lines.append(f"{idx}. {item}")

    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Audited Offline Ablation Study (Configs A-G)")
    parser.add_argument("--nthu-dir", type=str, default=str(PROJECT_ROOT / "data" / "NTHU-DDD"))
    parser.add_argument("--uta-dir", type=str, default=str(PROJECT_ROOT / "data" / "UTA-RLDD"))
    parser.add_argument("--uta-split", type=str, default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--configs", nargs="+", default=["A", "B", "C", "D", "E", "F", "G"], choices=list("ABCDEFG"))
    parser.add_argument("--max-videos", type=int, default=None, help="Limit sequences/videos per dataset")
    parser.add_argument("--max-seconds", type=float, default=None, help="Cap temporal sequence duration in seconds")
    parser.add_argument("--mrl-max-per-class", type=int, default=None, help="Cap MRL test images per class (default: full if --eval-mrl)")
    parser.add_argument("--eval-mrl", action="store_true", help="Run standalone MRL Eye Dataset test benchmark")
    parser.add_argument("--crop-mode", type=str, default="square", choices=["square", "box"], help="Eye crop geometry mode")
    parser.add_argument("--fusion-mode", type=str, default="avg_soft", choices=["avg_soft", "and"], help="Bilateral CNN probability fusion rule")
    parser.add_argument("--force-tflite", action="store_true", help="Run all configs (A-G) using TFLite-XNNPACK backend")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "output" / "evaluation"))
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("  AUDITED OFFLINE ABLATION FRAMEWORK (CONFIGS A - G, CPU-ONLY)  ")
    print("=" * 74)

    dataset_audit, dataset_report_md = generate_dataset_validation_report(PROJECT_ROOT)
    (out_dir / "dataset_validation_report.md").write_text(dataset_report_md, encoding="utf-8")
    (out_dir / "dataset_audit.json").write_text(json.dumps(dataset_audit, indent=2), encoding="utf-8")

    specs = collect_system_specs()
    isolated_mem = {
        "keras": measure_isolated_runtime_memory(prefer_tflite=False),
        "tflite": measure_isolated_runtime_memory(prefer_tflite=True),
    }

    # Verify MRL label mapping using TFLite first
    tmp_inf = EyeInference(prefer_tflite=True)
    label_check = verify_mrl_label_mapping(tmp_inf)
    del tmp_inf
    gc.collect()
    print(f"[OK] Label Mapping Verified : {label_check}")
    print(f"[OK] Isolated Peak RAM      : Keras={isolated_mem['keras'].get('peak_wset_mb')} MB | TFLite={isolated_mem['tflite'].get('peak_wset_mb')} MB")

    mrl_eval = evaluate_mrl_standalone(max_per_split_cls=args.mrl_max_per_class) if args.eval_mrl else None

    nthu_mode, nthu_units = discover_nthu_units(Path(args.nthu_dir), max_videos=args.max_videos)
    uta_mode, uta_units = discover_uta_units(Path(args.uta_dir), split=args.uta_split, max_videos=args.max_videos)
    print(f"[*] NTHU-DDD discovered     : {len(nthu_units)} unit(s) (mode={nthu_mode})")
    print(f"[*] UTA-RLDD discovered     : {len(uta_units)} unit(s) (mode={uta_mode})")

    process_handle = psutil.Process(os.getpid())
    per_unit_rows = []
    summary_rows = []

    # Cache active runtime so only ONE model runtime (Keras OR TFLite) stays resident at once
    active_runtime = None
    active_prefer_tflite = None

    datasets = [("NTHU-DDD", nthu_units), ("UTA-RLDD", uta_units)]

    for cfg_key in args.configs:
        cfg = ABLATION_CONFIGS[cfg_key]
        use_tflite = True if args.force_tflite else cfg.prefer_tflite
        if active_runtime is None or active_prefer_tflite != use_tflite:
            if active_runtime is not None:
                del active_runtime
                tf.keras.backend.clear_session()
                gc.collect()
            active_runtime = EyeInference(prefer_tflite=use_tflite)
            active_prefer_tflite = use_tflite

        for ds_name, units in datasets:
            if not units:
                continue
            print(f"\n[*] Evaluating {ds_name} -> {cfg.name} ({len(units)} unit(s))...")
            unit_results = []
            for u in units:
                res = evaluate_unit(
                    u,
                    cfg,
                    active_runtime,
                    process_handle,
                    max_seconds=args.max_seconds,
                    crop_mode=args.crop_mode,
                    fusion_mode=args.fusion_mode,
                )
                per_unit_rows.append({"dataset": ds_name, **res})
                unit_results.append(res)
                print(
                    f"    - {u['unit_id']}: scored={res['scored_frames']}/{res['total_frames']}, "
                    f"CNN={res['cnn_invocation_rate_pct']}%, Skip={res['total_cnn_skip_rate_pct']}%, "
                    f"avg={res['avg_latency_ms']}ms ({res['sustained_fps']} FPS), F1={res['f1_pct']}%"
                )

            agg = aggregate_dataset_config(ds_name, cfg, unit_results, isolated_mem)
            summary_rows.append(agg)

    # Sort outputs neatly by (dataset, config)
    summary_rows.sort(key=lambda r: (r["dataset"], r["config"]))
    per_unit_rows.sort(key=lambda r: (r["dataset"], r["config"], r["unit_id"]))

    # Verify identical scored sample counts across all evaluated configs per dataset
    for ds_name, units in datasets:
        if not units:
            continue
        ds_summaries = [r for r in summary_rows if r["dataset"] == ds_name]
        scored_counts = {r["config"]: r["scored_frames"] for r in ds_summaries}
        assert len(set(scored_counts.values())) <= 1, f"Sample mismatch across configs on {ds_name}: {scored_counts}"

    is_sanity = (args.max_videos is not None) or (args.max_seconds is not None) or (args.mrl_max_per_class is not None)

    export_csv(out_dir / "per_unit_results.csv", per_unit_rows)
    export_csv(out_dir / "ablation_summary.csv", summary_rows)
    export_markdown_report(
        out_dir / "ablation_report.md",
        summary_rows,
        specs,
        label_check,
        dataset_report_md,
        isolated_mem,
        mrl_eval,
        is_sanity=is_sanity,
    )

    clean_summary = [{k: v for k, v in r.items() if not k.startswith("_")} for r in summary_rows]
    pose_breakdown = {
        f"{r['dataset']}_{r['config']}": r["_pose_stability"]
        for r in summary_rows
        if r.get("_pose_stability")
    }
    json_payload = {
        "is_sanity_subset": is_sanity,
        "specs": specs,
        "isolated_runtime_memory": isolated_mem,
        "label_verification": label_check,
        "dataset_audit": dataset_audit,
        "mrl_standalone_eval": mrl_eval,
        "ablation_summary": clean_summary,
        "pose_stability_breakdown": pose_breakdown,
        "unresolved_limitations": UNRESOLVED_LIMITATIONS,
    }
    raw_preds_payload = {
        f"{r['dataset']}_{r['config']}": r["_raw_payload"]
        for r in summary_rows
        if "_raw_payload" in r
    }
    (out_dir / "predictions_by_config.json").write_text(json.dumps(raw_preds_payload), encoding="utf-8")
    (out_dir / "ablation_results.json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 74)
    print(f"[OK] Saved audited outputs to: {out_dir}")
    print("=" * 74)


if __name__ == "__main__":
    main()
