# Phase 1 — Initial Code & Architecture Audit

**Repository:** `Driver-Drowsiness-Detection` (`backup-pre-final-audit` created at commit `b20ff8d`)  
**Audit Scope:** Full end-to-end inspection of `main.py`, all `src/` modules, `notebooks/`, `test/`, `evaluation/`, and `output/evaluation_sanity_audited/`.

---

## 1. End-to-End Frame Processing Pipeline

A frame enters the application (`main.py`) and traverses 8 deterministic stages:

1. **Frame Acquisition (`src/video_stream.py` / `main.py`)**:
   - **Webcam Mode:** Threaded DirectShow/OpenCV `VideoStream` (`640×480`, `MJPG`, `CAP_PROP_BUFFERSIZE=1`), wall-clock timestamp `now_sec = time.time()`.
   - **Video File Mode (`--source`):** Synchronous `cv2.VideoCapture`, video timestamp `now_sec = frame_idx / video_fps` (`video_fps = cap.get(CAP_PROP_FPS) or 30.0`), strictly monotonic MediaPipe timestamp `current_timestamp_ms = max(last_timestamp_ms + 1, int(now_sec * 1000))`.
2. **Facial Landmark Extraction (`src/face_detection.py` -> `FaceDetector`)**:
   - Converts BGR → RGB and runs MediaPipe `FaceLandmarker` (`model/face_landmarker.task`, `num_faces=1`, confidence `0.5/0.5/0.5`, 478 3D landmarks) in `VIDEO` mode (live/video) or `IMAGE` mode (static evaluation).
3. **3D Head Pose & Nodding (`src/head_pose.py` -> `HeadPoseEstimator`)**:
   - Solves `cv2.solvePnP(..., flags=cv2.SOLVEPNP_ITERATIVE)` with 6 canonical 3D anthropometric model points (`[1, 152, 33, 263, 61, 291]`), pinhole intrinsic assumption `f = frame_width`, `c = (W/2, H/2)`, zero distortion.
   - Extracts `(pitch, yaw, roll)` via `cv2.Rodrigues` + `cv2.RQDecomp3x3`.
   - `detect_nod(pitch, current_time)`: triggers `is_nodding = True` when `pitch < -12.0°` continuously for `nod_duration >= 1.2 s`.
4. **Geometric Eye & Mouth Extraction (`src/eye_detection.py`, `src/yawn_detection.py`)**:
   - `EyeDetector(padding=15)` in `main.py` (default `20` in class) crops bounding boxes around `LEFT_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]` and `RIGHT_EYE_LANDMARKS = [362, 385, 387, 263, 373, 380]`.
   - `calculate_ear`: bilateral 6-point Eye Aspect Ratio `(||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)`.
   - `calculate_mar`: Mouth Aspect Ratio `||lm[14]-lm[13]|| / ||lm[61]-lm[291]||`; `is_yawning` checks `mar > mar_thresh`.
5. **Periocular Occlusion Detection (`src/occlusion.py` -> `OcclusionDetector`)**:
   - Computes per-crop grayscale weighted photometric score: `0.40 * tint_score + 0.35 * uniformity_score + 0.25 * dark_score` (`mean_dark_thresh=65.0`, `variance_thresh=20.0`, `dark_pixel_ratio_thresh=0.45`, dark pixel cutoff `< 50`).
   - Frame vote = `bilateral >= 0.50 and left >= 0.40 and right >= 0.40`; 10-frame rolling window (`history_size=10`, `sunglasses_vote_thresh=0.6`).
6. **Personalized Calibration & Dynamic Gating (`src/calibration.py` -> `CalibrationManager`)**:
   - First `calibration_duration=5.0 s` (`min_samples=30`), admits samples satisfying `|pitch| < 18.0°`, `|yaw| < 45.0°`, `mar < 0.45`, and `ear > 0.18`.
   - Sets `base_ear_thresh = clip(mean_ear - 1.8 * std_ear, 0.20, 0.35)` and `base_mar_thresh = clip(max(0.55, mean_mar + 0.35), 0.55, 0.75)`.
   - Dynamic pitch compensation (`get_dynamic_thresholds(pitch)`): when calibrated and `pitch < 0.0`, multiplies `base_ear_thresh` by `1.0 - 0.25 * (min(45.0, |pitch|) / 45.0)`, clipped to `[0.18, 0.35]`.
7. **Cascaded Eye-State Inference (`src/eye_inference.py` -> `EyeInference`)**:
   - If `is_occluded`: skips CNN (`Occluded`).
   - Else if `avg_ear > ear_thresh`: geometric early-exit (`Awake`, skips CNN).
   - Else: calls `predict_pair(left_eye, right_eye)` -> BGR→RGB resize `(224, 224)` float32 `[0..255]` → EfficientNet-B0 (`MRL_fineTuned.tflite` or `.keras`) → probability `>= 0.5` maps to `Sleepy` (`1`), `< 0.5` maps to `Awake` (`0`).
8. **Temporal Multi-Cue State Machine (`src/drowsiness_logic.py` -> `DrowsinessDetector`) & Alarm (`src/alarm.py`)**:
   - Full Vision: `both_eyes_closed = left_eye_closed and right_eye_closed` persisted `> 2.0 s`, `yawn_duration > 3.0 s`, or `nod_duration > 1.2 s`.
   - Occluded Fallback: ignores ocular closure; relies on `nod_duration > 1.2 s`, `yawn_duration > 3.0 s`, or compound `nod_duration > 0.6 s and yawn_duration > 1.0 s`.
   - Temporal Confirmation Filter: requires `drowsiness_signal` continuously `> drowsiness_duration (1.5 s)` to output `"Drowsy"` (effective total minimum delay: `3.5 s` eyes, `4.5 s` yawn, `2.7 s` nod). Drives asynchronous `Alarm` thread.

---

## 2. Configurable Parameters & Thresholds Summary

| Module | Parameter | Default | Role |
| :--- | :--- | :--- | :--- |
| `main.py` | `--ear-thresh` | `0.28` | Pre/un-calibrated open-eye bypass cutoff |
| `main.py` | `--mar-thresh` | `0.60` | Pre/un-calibrated yawning MAR cutoff |
| `CalibrationManager` | `calibration_duration`, `min_samples` | `5.0 s`, `30` | Calibration window & minimum accepted frames |
| `CalibrationManager` | `max_pitch_deg`, `max_yaw_deg` | `18.0°`, `45.0°` | Head pose neutrality bounds during calibration |
| `CalibrationManager` | `ear` / `mar` admission filters | `ear > 0.18`, `mar < 0.45` | Blink/yawn rejection during baseline fit |
| `CalibrationManager` | `pitch_compensation_factor` | `0.25` | Downward-pitch EAR attenuation factor |
| `EyeDetector` | `padding` (`main.py` vs default) | `15 px` (`20 px` default) | Spatial context padding around 6 eye landmarks |
| `EyeInference` | `Sleepy` decision threshold | `p >= 0.50` | Binary sigmoid probability cutoff |
| `OcclusionDetector` | `mean_dark_thresh`, `variance_thresh`, `dark_pixel_ratio_thresh` | `65.0`, `20.0`, `0.45` | Photometric dark lens scoring parameters |
| `HeadPoseEstimator` | `nod_pitch_thresh`, `nod_duration_thresh` | `-12.0°`, `1.2 s` | Downward head-nod trigger |
| `DrowsinessDetector` | `eye_closed`, `yawn`, `nod`, `drowsiness_duration` | `2.0s`, `3.0s`, `1.2s`, `1.5s` | Temporal persistence & hysteresis confirmation |

---

## 3. Known Bugs, Architectural Suspects & Failure Points Identified in Phase 1

1. **Severe False-Negative Hypothesis on NTHU-DDD (`Recall = 8.4%` in sanity run):** Potential interacting causes requiring Phase 2 isolation:
   - Bilateral `AND` gating (`left_eye_closed and right_eye_closed`): if off-axis yaw (`~ -30°` in NTHU-DDD!) distorts the far-side eye crop so only 1 eye predicts `Sleepy`, the frame is predicted `Awake`.
   - Domain mismatch between MRL training eye crops (`~81×81` tight NIR grayscale crops) and `EyeDetector(padding=15)` (`640×480` RGB full-face bounding crops with eyebrows/frames/shadows).
   - Early-exit threshold (`ear_thresh = 0.28` or calibrated `~0.26–0.35`) skipping CNN on sleepy partially-closed / squinting eyes (`0.20 < EAR < 0.28`), OR NTHU-DDD frame labels representing sequence-level behaviors (slow blinking, nodding, yawning transitions where individual eyes appear open or mouth MAR is slightly below `0.60`).
2. **Calibration Bias / Low-EAR Rejection (`src/calibration.py` line 102):** `eyes_not_closed = ear > 0.18` discards open-eye frames for subjects whose resting camera-foreshortened EAR is naturally near `0.15–0.19` (observed in subject `005` med=`0.189` and `006` med=`0.147`). Meanwhile, `006_glasses_sleepyCombination` begins with `drowsy` frames inside `[0..5s]`.
3. **Head-Pose Pitch Sign & Yaw Coupling (`src/head_pose.py`):** Need to verify exact `RQDecomp3x3` pitch sign (`pitch < 0` for downward nod vs upward tilt — note earlier `head_pose_test.py` output: `Neutral Pose: Pitch=11.44, Nod Pose: Pitch=-8.68, Roll=180.00` — notice `Roll=180.00` indicates coordinate/projection-matrix orientation quirks under synthetic/real points!).
4. **Photometric Occlusion False Positives (`src/occlusion.py`):** Triggered on `18%` (`18/100`) of static UTA-RLDD images (`15/50` dim/closed-eye fatigue images + `3/50` active) because dark ambient cabin lighting + closed eyes produce `mean < 65` and `std < 20` without any sunglasses.
5. **Yawn MAR Bug/Edge Guard (`src/yawn_detection.py` lines 25–28):** Checks `if vertical_distance == 0: return 0.0`, but **does NOT check `if horizontal_distance == 0:`** (`ZeroDivisionError` risk if mouth corners collapse!).
6. **Temporal Reset Fragility (`src/drowsiness_logic.py`):** Any single missed frame (`1` blink recovery, `1` landmark jitter, or `1` unilateral misclassification) resets `eye_close_start` / `yawning_start` / `drowsy_start` instantaneously to `None` with **zero hysteresis / grace window**.
7. **Evaluation Scope Limitations (`evaluation/ablation_eval.py`):** Lacks P50 latency, MRL subject-independent evaluation, statistical confidence intervals / McNemar paired tests, full dataset run (`27` NTHU sequences, `11,787` UTA images, `16,970` MRL test images), and literature novelty table.

---

## 4. Candidate Files for Controlled Phase 3 Improvements

- `src/eye_detection.py`, `src/yawn_detection.py` (crop geometry / `horizontal_distance == 0` guard if needed)
- `src/eye_inference.py` (confidence/threshold/batch optimization if justified by Phase 2)
- `src/calibration.py` (robust median/MAD outlier rejection & calibration admission checks)
- `src/head_pose.py` (verify `solvePnP` sign & compensation direction)
- `src/occlusion.py` (relative periocular-to-face luminance normalization to fix low-light/closed-eye false triggers)
- `src/drowsiness_logic.py` (short grace-window / hysteresis smoothing if justified by tests)
- `main.py` & `evaluation/` (reproducible metrics, full baselines, plots, statistics, report generation)
