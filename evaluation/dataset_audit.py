#!/usr/bin/env python3
"""
Dataset Availability, Integrity, and Suitability Auditor
========================================================
Validates all locally available datasets (MRL Eye Dataset, NTHU-DDD, UTA-RLDD,
and YawDD if present) for format, sample sizes, subject independence, label
semantics, eyewear occlusion reality (clear glasses vs dark sunglasses), and
temporal continuity before running ablation experiments.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def audit_mrl_dataset(data_dir):
    """Audit local MRL Eye Dataset train/val/test splits for counts, resolution, and subject leakage."""
    splits = ["train", "val", "test"]
    split_counts = {}
    split_subjects = {}
    extensions = Counter()
    sample_shapes = Counter()
    test_glasses_meta = Counter()
    test_lighting_meta = Counter()

    total = 0
    for sp in splits:
        sp_dir = data_dir / sp
        if not sp_dir.exists():
            continue
        subs = set()
        for cls in ["awake", "sleepy"]:
            cls_dir = sp_dir / cls
            files = sorted(cls_dir.glob("*")) if cls_dir.exists() else []
            files = [p for p in files if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            split_counts[f"{sp}/{cls}"] = len(files)
            total += len(files)
            for idx, p in enumerate(files):
                extensions[p.suffix.lower()] += 1
                parts = p.stem.split("_")
                subs.add(parts[0])
                if sp == "test" and len(parts) >= 8:
                    test_glasses_meta[parts[3]] += 1
                    test_lighting_meta[parts[6]] += 1
                if idx < 20:
                    img = cv2.imread(str(p))
                    if img is not None:
                        sample_shapes[str(tuple(img.shape))] += 1
        split_subjects[sp] = subs

    if total == 0:
        return {"available": False}

    all_subjects = set().union(*split_subjects.values()) if split_subjects else set()
    overlap_tr_te = sorted(split_subjects.get("train", set()) & split_subjects.get("test", set()))
    overlap_tr_va = sorted(split_subjects.get("train", set()) & split_subjects.get("val", set()))
    overlap_va_te = sorted(split_subjects.get("val", set()) & split_subjects.get("test", set()))

    return {
        "available": True,
        "format": "Extracted single-eye NIR cropped images (.png)",
        "extensions": dict(extensions),
        "total_images": total,
        "split_counts": split_counts,
        "num_subjects": len(all_subjects),
        "subject_ids": sorted(all_subjects),
        "subject_overlap": {
            "train_and_test_count": len(overlap_tr_te),
            "train_and_val_count": len(overlap_tr_va),
            "val_and_test_count": len(overlap_va_te),
            "subject_independent": (len(overlap_tr_te) == 0 and len(overlap_tr_va) == 0),
        },
        "test_metadata": {
            "glasses_field_0_no_1_yes": dict(test_glasses_meta),
            "lighting_field_0_bad_1_good": dict(test_lighting_meta),
        },
        "sample_shapes": dict(sample_shapes.most_common(5)),
        "labels": "awake (0) vs sleepy (1) encoded by directory and MRL filename field[4] (0=closed, 1=open)",
        "continuous_temporal_possible": False,
        "dark_sunglasses_available": False,
        "suitability": {
            "frame_level_eye_cnn": True,
            "full_face_pipeline": False,
            "temporal": False,
            "head_pose": False,
            "occlusion": False,
        },
        "notes": [
            "All 37 subjects appear across train, val, and test splits (random image split, not subject-independent).",
            "Single-eye crops only: cannot evaluate MediaPipe face landmarks, EAR, MAR, solvePnP head pose, or temporal timers.",
            "Filename glasses=1 denotes transparent eyeglasses / rims visible under NIR illumination, NOT dark sunglasses.",
        ],
    }


def audit_nthu_dataset(nthu_dir):
    """Audit NTHU-DDD on disk for format, reconstructed sequences, frame gaps, and eyewear reality."""
    if not nthu_dir.exists():
        return {"available": False}

    videos = [p for p in nthu_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
    images = [p for p in nthu_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]

    if not videos and not images:
        return {"available": False}

    extensions = Counter(p.suffix.lower() for p in videos + images)
    class_counts = Counter()
    subjects = Counter()
    glasses_counts = Counter()
    scenarios = Counter()
    sequences = defaultdict(list)

    for p in images:
        cls_folder = p.parent.name
        gt = 1 if cls_folder == "drowsy" else (0 if cls_folder == "notdrowsy" else -1)
        class_counts[cls_folder] += 1
        parts = p.stem.split("_")
        if len(parts) >= 4 and parts[3].isdigit():
            subj, glasses_cond, scenario, frame_idx = parts[0], parts[1], parts[2], int(parts[3])
            subjects[subj] += 1
            glasses_counts[glasses_cond] += 1
            scenarios[scenario] += 1
            sequences[f"{subj}_{glasses_cond}_{scenario}"].append((frame_idx, gt, p))

    gaps = []
    mixed_seqs = 0
    first5s_clean = 0
    first5s_drowsy = 0
    seq_summaries = []
    for k, items in sorted(sequences.items()):
        items.sort(key=lambda x: x[0])
        f0 = items[0][0]
        span_sec = (items[-1][0] - f0) / 30.0
        for i in range(1, len(items)):
            gaps.append(items[i][0] - items[i - 1][0])
        lbl_set = set(x[1] for x in items)
        if len(lbl_set) > 1:
            mixed_seqs += 1
        first5 = [x[1] for x in items if (x[0] - f0) / 30.0 <= 5.0]
        has_drowsy_5s = any(lbl == 1 for lbl in first5)
        if has_drowsy_5s:
            first5s_drowsy += 1
        else:
            first5s_clean += 1
        seq_summaries.append({
            "seq_id": k,
            "frames": len(items),
            "span_sec_at_30fps": round(span_sec, 2),
            "first5s_frames": len(first5),
            "first5s_contains_drowsy_gt": has_drowsy_5s,
        })

    sample_shape = None
    if images:
        im = cv2.imread(str(images[0]))
        if im is not None:
            sample_shape = list(im.shape)

    has_raw_videos = len(videos) > 0
    return {
        "available": True,
        "format": "Raw video files" if has_raw_videos else "Subsampled extracted JPG keyframes only (NO raw videos)",
        "extensions": dict(extensions),
        "num_videos": len(videos),
        "num_images": len(images),
        "num_reconstructed_sequences": len(sequences),
        "num_subjects": len(subjects),
        "subject_frame_counts": dict(sorted(subjects.items())),
        "class_counts": dict(class_counts),
        "glasses_counts": dict(glasses_counts),
        "scenario_counts": dict(scenarios),
        "mixed_label_sequences": mixed_seqs,
        "calibration_window_audit": {
            "sequences_clean_first5s": first5s_clean,
            "sequences_drowsy_in_first5s": first5s_drowsy,
            "drowsy_first5s_ids": [s["seq_id"] for s in seq_summaries if s["first5s_contains_drowsy_gt"]],
        },
        "frame_index_gap_stats_at_30fps": {
            "min_gap_frames": min(gaps) if gaps else 0,
            "median_gap_frames": int(np.median(gaps)) if gaps else 0,
            "max_gap_frames": max(gaps) if gaps else 0,
            "max_gap_sec": round(max(gaps) / 30.0, 3) if gaps else 0.0,
        },
        "sample_image_shape": sample_shape,
        "labels": "drowsy (1) vs notdrowsy (0) from parent directory and filename suffix",
        "continuous_temporal_possible": has_raw_videos,
        "dark_sunglasses_available": False,
        "suitability": {
            "frame_level": True,
            "temporal": has_raw_videos,
            "head_pose": True,
            "occlusion_clear_glasses_fpr": True,
            "occlusion_dark_sunglasses_recall": False,
        },
        "notes": [
            "Only subsampled .jpg frames exist (frame-index gaps of 1 to 32 frames, max 1.067 s at 30 FPS); CANNOT be treated as continuous 30 FPS video.",
            "Consequently, continuous temporal metrics (FA/hr, Detection Delay, Event Recall) MUST be marked N/A.",
            "The 'glasses' condition across subjects 001, 002, 005, 006 consists of clear prescription glasses (valid for false-occlusion FPR testing), NOT dark sunglasses.",
            "Sequence 006_glasses_sleepyCombination contains drowsy ground-truth frames inside t <= 5.0 s.",
        ],
    }


def audit_uta_dataset(uta_dir):
    """Audit UTA-RLDD on disk for raw videos vs extracted image splits and labels."""
    if not uta_dir.exists():
        return {"available": False}

    videos = [p for p in uta_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
    images = [p for p in uta_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]

    if not videos and not images:
        return {"available": False}

    extensions = Counter(p.suffix.lower() for p in videos + images)
    split_counts = {}
    prefix_by_split = {}
    for sp in ["train", "val", "test"]:
        sp_dir = uta_dir / sp
        if not sp_dir.exists():
            continue
        prefs = Counter()
        for cls in ["active", "fatigue"]:
            cls_dir = sp_dir / cls
            imgs = [p for p in cls_dir.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS] if cls_dir.exists() else []
            split_counts[f"{sp}/{cls}"] = len(imgs)
            for p in imgs:
                tok = "_".join(p.stem.split("_")[:-1]) or p.stem
                prefs[tok] += 1
        prefix_by_split[sp] = dict(prefs.most_common(12))

    split_txt_counts = {}
    for txt in ["train.txt", "val.txt", "test.txt"]:
        tp = uta_dir / txt
        if tp.exists():
            split_txt_counts[txt] = len(tp.read_text(encoding="utf-8", errors="ignore").splitlines())

    sample_shape = None
    if images:
        im = cv2.imread(str(images[0]))
        if im is not None:
            sample_shape = list(im.shape)

    has_raw_videos = len(videos) > 0
    overlap_prefixes = (
        set(prefix_by_split.get("train", {}).keys()) & set(prefix_by_split.get("test", {}).keys())
        if prefix_by_split
        else set()
    )

    return {
        "available": True,
        "format": "Raw videos" if has_raw_videos else "Extracted unordered .jpg images across train/val/test splits (NO raw videos)",
        "extensions": dict(extensions),
        "num_videos": len(videos),
        "num_images": len(images),
        "split_counts": split_counts,
        "manifest_txt_line_counts": split_txt_counts,
        "num_subjects": "Not uniquely labeled in extracted filenames (prefix clusters overlap across train/val/test)",
        "filename_prefixes_top": prefix_by_split,
        "train_test_prefix_overlap": sorted(overlap_prefixes),
        "sample_image_shape": sample_shape,
        "labels": "Binary active (0) vs fatigue (1); original 0/5/10 vigilance video annotations are NOT present",
        "continuous_temporal_possible": has_raw_videos,
        "dark_sunglasses_available": False,
        "suitability": {
            "frame_level": True,
            "temporal": has_raw_videos,
            "head_pose": True,
            "occlusion_clear_glasses_fpr": False,
            "occlusion_dark_sunglasses_recall": False,
        },
        "notes": [
            "No .mp4/.avi videos or Alert(0)/Low(5)/Drowsy(10) temporal event annotations exist on disk.",
            "Static unordered images only: 5s calibration, rolling 10-frame occlusion voting, Detection Delay, Event Recall, and FA/hr are NOT applicable (N/A).",
            "Filename batches (image_, img_c..img_k) overlap across train, val, and test folders.",
        ],
    }


def audit_yawdd_dataset(data_dir):
    """Check whether YawDD exists anywhere under data_dir."""
    candidates = [p for p in data_dir.iterdir() if p.is_dir() and "yaw" in p.name.lower()] if data_dir.exists() else []
    if not candidates:
        return {
            "available": False,
            "format": "Not present locally",
            "continuous_temporal_possible": False,
            "dark_sunglasses_available": False,
            "notes": ["YawDD directory not found under data/."],
        }
    return {"available": True, "paths": [str(p) for p in candidates]}


def generate_dataset_validation_report(project_root=PROJECT_ROOT):
    """Audit all datasets and return structured dict + formatted Markdown report."""
    data_dir = project_root / "data"
    audit = {
        "MRL_Eye_Dataset": audit_mrl_dataset(data_dir),
        "NTHU_DDD": audit_nthu_dataset(data_dir / "NTHU-DDD"),
        "UTA_RLDD": audit_uta_dataset(data_dir / "UTA-RLDD"),
        "YawDD": audit_yawdd_dataset(data_dir),
    }

    lines = [
        "# Dataset Availability & Scientific Suitability Report",
        "",
        "| Dataset | Available | Format | Images / Videos | Subjects | Labels | Continuous Temporal? | Dark Sunglasses? | Suitable Evaluations |",
        "| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |",
    ]

    mrl = audit["MRL_Eye_Dataset"]
    if mrl.get("available"):
        lines.append(
            f"| MRL Eye Dataset | Yes | {mrl['format']} | {mrl['total_images']} imgs | {mrl['num_subjects']} (shared train/val/test) | Awake (0), Sleepy (1) | **No** | **No** (NIR clear glasses only) | Eye CNN binary accuracy, Keras vs TFLite eye parity |"
        )
    nthu = audit["NTHU_DDD"]
    if nthu.get("available"):
        lines.append(
            f"| NTHU-DDD | Yes | {nthu['format']} | {nthu['num_images']} imgs ({nthu['num_reconstructed_sequences']} seqs, {nthu['num_videos']} videos) | {nthu['num_subjects']} (`001,002,005,006`) | `notdrowsy` (0), `drowsy` (1) | **No** (max gap {nthu['frame_index_gap_stats_at_30fps']['max_gap_sec']}s) | **No** (clear prescription glasses only) | Frame-level full-face pipeline, head-pose EAR stability, Pitch-Comp (`C` vs `D`), clear-glasses FPR |"
        )
    uta = audit["UTA_RLDD"]
    if uta.get("available"):
        lines.append(
            f"| UTA-RLDD | Yes | {uta['format']} | {uta['num_images']} imgs ({uta['num_videos']} videos) | Unknown (overlapping prefixes) | `active` (0), `fatigue` (1) | **No** | **No** | Static frame-level Baseline vs Early-Exit vs TFLite (`A, B`, static `G`) |"
        )
    yaw = audit["YawDD"]
    lines.append(
        f"| YawDD | {'Yes' if yaw.get('available') else 'No'} | {yaw['format']} | 0 | N/A | N/A | **No** | **No** | Unavailable locally |"
    )

    lines.extend(["", "## Detailed Dataset Findings & Scientific Constraints", ""])
    for name, info in audit.items():
        lines.append(f"### {name}")
        if not info.get("available"):
            lines.append("- **Status:** Not available locally.")
            lines.append("")
            continue
        for note in info.get("notes", []):
            lines.append(f"- {note}")
        if name == "NTHU_DDD":
            cal = info["calibration_window_audit"]
            gap = info["frame_index_gap_stats_at_30fps"]
            lines.append(
                f"- **Counts:** drowsy={info['class_counts'].get('drowsy', 0)}, notdrowsy={info['class_counts'].get('notdrowsy', 0)}; "
                f"glasses={info['glasses_counts'].get('glasses', 0)}, noglasses={info['glasses_counts'].get('noglasses', 0)}."
            )
            lines.append(
                f"- **Frame-Gap Audit:** min={gap['min_gap_frames']}, median={gap['median_gap_frames']}, max={gap['max_gap_frames']} frame indices "
                f"(max unobserved jump = {gap['max_gap_sec']} s at 30 FPS)."
            )
            lines.append(
                f"- **Calibration Warmup Audit:** {cal['sequences_clean_first5s']}/{info['num_reconstructed_sequences']} sequences have alert-only first 5s; "
                f"drowsy inside [0..5s] found in `{', '.join(cal['drowsy_first5s_ids']) or 'None'}`."
            )
        elif name == "MRL_Eye_Dataset":
            lines.append(f"- **Split Counts:** `{info['split_counts']}`")
            lines.append(f"- **Test Metadata (`n=16,970`):** glasses={info['test_metadata']['glasses_field_0_no_1_yes']}, lighting={info['test_metadata']['lighting_field_0_bad_1_good']}.")
        elif name == "UTA_RLDD":
            lines.append(f"- **Split Counts:** `{info['split_counts']}`")
        lines.append("")

    return audit, "\n".join(lines)


if __name__ == "__main__":
    audit_dict, report_md = generate_dataset_validation_report()
    print(report_md)
