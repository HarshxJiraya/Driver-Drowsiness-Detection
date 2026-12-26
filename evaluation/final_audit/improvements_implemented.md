# Improvements Implemented (Phase 3 Engineering Log)

Every modification below traces directly to a quantitative root cause established in Phase 2 (`evaluation/final_audit/root_cause_analysis.md`) while preserving backward-compatible APIs and existing unit test contracts (`test/run_all_tests.py`).

---

## 1. Aspect-Ratio-Preserving Proportional Square Eye Crops (`src/eye_detection.py`)
- **Problem Diagnosed (RC1):** MRL Eye Dataset training images are square (`83x83` / `86x86`), whereas fixed pixel padding (`EyeDetector(padding=15)`) cropped flat horizontal rectangles (`~61x36` on 640x480 NTHU; `~164x63` on 896x592 UTA). Resizing rectangular boxes to `224x224` stretched horizontal closed-eyelid crevices vertically by `1.7–2.6x` into open-pupil artifacts, reducing closed-eye (`EAR <= 0.18`) recall to **34.88%** (NTHU) and **29.41%** (UTA).
- **Change Implemented (`EyeDetector`):** Added `crop_mode="square"`, `square_scale=1.8`, `min_half_size=12` (default on) in [`src/eye_detection.py`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/src/eye_detection.py). Centers a square ROI of half-width `max(12, round(1.8 * inter_canthal_eye_width / 2))` around the 6-point eye centroid, matching MRL training geometry across arbitrary camera resolutions and distances, while retaining legacy `crop_mode="box"` for controlled before/after ablation.
- **Measured Effect (Phase 2 Diagnostic):** Recovering square aspect ratio increased closed-eye (`EAR <= 0.18`) recall from **34.88% -> 96.12%** on NTHU and **29.41% -> 81.51%** (`100.0%` precision) on UTA-RLDD/test using identical `MRL_fineTuned.tflite` weights.

## 2. Soft Bilateral Eye Probability Fusion + Glitch Hysteresis (`src/drowsiness_logic.py`, `main.py`, `evaluation/ablation_eval.py`)
- **Problem Diagnosed (RC2 & RC5):** Strict boolean `left_eye_closed and right_eye_closed` misses drowsy frames under off-axis yaw (`-23°` to `-35°` on NTHU) when one eye is foreshortened or shadowed (`Subject 002`: `30.0%` vs `46.99%–60.24%`). Meanwhile, `DrowsinessDetector` reset all accumulated timers immediately on a single `False` glitch frame (`0.033s`).
- **Change Implemented (`DrowsinessDetector`):**
  - Added optional `left_eye_prob`, `right_eye_prob` inputs to `update(...)`: declares bilateral closure when `(pL + pR) / 2 >= 0.50` AND `min(pL, pR) >= 0.25` (suppressing asymmetric single-eye shadow winks while recovering off-axis closures); falls back cleanly to `left_eye_closed and right_eye_closed` if probabilities are omitted.
  - Added `glitch_grace_s=0.20` using `last_eye_closed_time` and `last_drowsy_signal_time`, tolerating `<= 0.20s` landmark/CNN dropouts while immediately resetting across occlusion switches or gaps `>= 0.20s` (verified in [`evaluation/temporal_probe.py`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/temporal_probe.py): `0` false alerts on 15s normal blinks, `True` alert despite 2 single-frame glitches in a 4.9s closure).

## 3. Skin-Luminance-Normalized Periocular Occlusion Gate (`src/occlusion.py`, `main.py`, `evaluation/ablation_eval.py`)
- **Problem Diagnosed (RC3):** `OcclusionDetector` relied strictly on crop-internal brightness (`mean < 65, std < 20`), triggering **14.99% (`136/907`)** false sunglasses alerts on dim cabin frames in `UTA-RLDD/test` (`eye_mean = 44.8`, `face_skin_mean = 91.77`, ratio `0.512`).
- **Change Implemented (`OcclusionDetector`):**
  - Added `OcclusionDetector.sample_facial_skin_luminance(frame, face_landmarks)` sampling non-ocular forehead/upper-cheek landmarks `(10, 117, 346, 50, 280)`.
  - Added optional `face_skin_luminance=None` and `max_eye_face_ratio=0.42` in `detect(...)`. When facial skin luminance exceeds `15.0`, frames whose periocular-to-skin luminance ratio is `>= 0.42` are rejected as uniform low-light illumination rather than dark sunglasses lenses (reducing dim-cabin false triggers on Phase 2 CSVs from **14.99% -> 0.11–1.21%** while retaining **60/60 (100%)** sensitivity on simulated ISO Category 2/3 `tau=0.20–0.25` tinted lenses).

## 4. Robust Median/MAD Calibration & Camera-Tilt Pitch Baseline (`src/calibration.py`, `main.py`, `evaluation/ablation_eval.py`)
- **Problem Diagnosed (RC4):** Requiring `ear > 0.18` rejected >50% of alert narrow-aperture frames (`Subject 005` alert median EAR `0.254`), non-robust `mean - 1.8*std` performed worse than fixed `0.28` (`52.74%` vs `52.88%` F1), and fixed `pitch < -12°` ignored camera elevation (`+5.3°` to `+11.4°` neutral pitch in NTHU).
- **Change Implemented (`CalibrationManager`):**
  - Lowered acceptance gate to `ear > 0.10`, replaced `mean/std` with outlier-resistant `median` and scaled `MAD = 1.4826 * median(|x - med|)` with biological clamp `[0.15, 0.35]` (Task 3 sweep: precision `75.28% -> 80.06%`, FPR `12.17% -> 9.23%`, F1 `52.74% -> 53.86%`).
  - Records neutral `baseline_pitch = median(pitch_samples)` during warmup and exposes `get_relative_pitch(pitch)` so both dynamic EAR pitch compensation and `HeadPoseEstimator.detect_nod(...)` operate relative to calibrated dashboard mount tilt.

## 5. Mouth Aspect Ratio Zero-Division Guard (`src/yawn_detection.py`)
- **Change Implemented:** Added `horizontal_distance == 0` guard in `calculate_mar(...)` returning `0.0` safely on degenerate landmark projections.
