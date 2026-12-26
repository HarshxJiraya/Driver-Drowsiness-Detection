# Phase 2 Root-Cause Analysis

**Audit Date:** December 3, 2026  
**Baseline Codebase Reference:** Git branch `backup-pre-final-audit` (commit `b20ff8d`)  
**Evidence Sources:**
- [`evaluation/final_audit/phase2_summary.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/phase2_summary.json)
- [`evaluation/final_audit/phase2_deep_analysis.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/phase2_deep_analysis.json)
- [`evaluation/final_audit/phase2_pose_and_occ.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/phase2_pose_and_occ.json)
- [`evaluation/final_audit/mrl_subject_independent_results.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/mrl_subject_independent_results.json)
- [`evaluation/final_audit/temporal_probe_results.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/temporal_probe_results.json)
- [`output/evaluation_sanity_audited/ablation_summary.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/output/evaluation_sanity_audited/ablation_summary.csv)

---

## Executive Summary of Root Causes

Our pre-audit sanity evaluation produced **8.40% recall / 14.71% F1** on NTHU-DDD (`n=477` scored frames) and **16.0% recall / 27.59% F1** on UTA-RLDD (`n=100` sampled frames) under Config E/F/G, with **18.0% false sunglasses occlusion triggers** on unoccluded UTA-RLDD frames. Systematic isolation experiments across all 8 diagnostic tasks reveal **five coupled engineering root causes** plus **one intrinsic dataset label ceiling**:

| # | Root Cause Category | Quantitative Evidence Before Fix | Impact on System |
|---|---|---|---|
| **RC1** | **Aspect-Ratio Distortion in `EyeDetector(padding=15)`** | MRL Eye training patches are square (`83x83` / `86x86`); fixed `padding=15` crops flat boxes (`61x36` on NTHU, `164x63` on UTA), stretched ~2x vertically by `cv2.resize(..., (224,224))`. Closed-eye (`EAR <= 0.18`) CNN recall is only **34.88%** (NTHU) and **29.41%** (UTA), jumping to **96.12%** / **81.51%** with proportional `1.8x` square crops (`sq18_AVG`). | Primary algorithmic cause of massive eye-closure false negatives. |
| **RC2** | **Strict Bilateral `AND` Gate Under Off-Axis Yaw** | NTHU camera yaw median is **`-23.2°` to `-35.1°`** (`1,360 / 1,464` frames at `|yaw| > 20°`). Asymmetric foreshortening/shadowing causes one eye to pass or dip near 0.5 while the other is confident: `sq18_AND` gets **35.57%** NTHU recall vs **40.61%** (`sq18_AVG`), and Subject 002 `30.0%` vs `46.99%`->`60.24%`. | Suppresses genuine eye closures during head turns / off-axis webcam placement. |
| **RC3** | **Global-Only Luminance Occlusion Threshold** | `OcclusionDetector` inspects dark/low-variance pixels only inside the eye crop (`mean < 65, std < 20`). Dim cabin lighting in `UTA-RLDD/test` drives `eye_mean` down to **44.8** while surrounding facial skin also darkens (`face_skin_mean = 91.77`, `eye_face_ratio = 0.512`), triggering **14.99% (`136/907`)** false sunglasses activations. | Disables eye CNN on ~15–18% of unoccluded dim-cabin frames, dropping UTA recall (`26% -> 16%`). |
| **RC4** | **Calibration Filter Bias & Static Camera Pitch Assumption** | `CalibrationManager` requires `ear > 0.18`, rejecting >50% of alert frames for narrow-aperture subjects (`005` alert `EAR med=0.254`; `002` `med=0.256`), and uses non-robust `mean - 1.8*std`, performing *worse* than fixed `0.28` (`52.74%` vs `52.88%` F1). Meanwhile NTHU subjects exhibit `+5.28°` to `+11.41°` neutral upward pitch, blocking fixed `-12°` head-nod triggers. | Biased personal thresholds & camera-angle-dependent nod misses. |
| **RC5** | **Additive Temporal Timers & Zero Glitch Hysteresis** | `DrowsinessDetector` chains `2.0s` closure + `1.5s` confirmation (**3.567s** total delay; **4.567s** for yawn) and resets *both* timers to zero on a single `False` glitch frame (`total_closed_4p9s_with_2_glitches_alerted: false`, max timer `0.033s`). | Slow alert onset and brittle resets under 1-frame landmark/CNN dropouts. |
| **RC6** | **MRL Subject Overlap vs Clip-Level Benchmark Labels** | MRL has 37 subjects across train/val/test (`96.22%` leaked vs **`92.31%`** strictly unseen `s0032..s0037`). Meanwhile NTHU/UTA labels tag *sequence/episode state*, so open-eye inter-blink/yawn frames (`EAR > 0.28`, `n=123/655` NTHU drowsy) show **0.0%** eye-closure probability. | Overstates standalone MRL generalization (`+3.91 pp`) and imposes a frame-level ceiling on NTHU/UTA. |

---

## Detailed Task-by-Task Diagnostic Findings

### Task 1: CNN Eye-State Classifier & Preprocessing Parity (`n=1,464` NTHU, `n=907` UTA-RLDD/test)
- **Training-Inference Alignment:** Verified `notebooks/eye_model_training.ipynb` feeds uint8/float32 RGB images resized to `(224, 224, 3)` in `[0, 255]` to `EfficientNetB0` with `{0: 'awake', 1: 'sleepy'}`. `src/eye_inference.py` matches `[0, 255]` float32 RGB and `{0: 'Awake', 1: 'Sleepy'}` (`notebooks/evaluation.ipynb` has only a printout label typo in `classification_report`, not in the model).
- **The Crop Geometry Bug:** MRL patches are square (`83x83` / `86x86`) and include eyebrow/lid context. `EyeDetector(padding=15)` produces wide rectangular boxes (`~61x36` in 640x480 NTHU, `~164x63` in 896x592 UTA), distorting aspect ratio by ~1.7–2.6x upon resizing to `224x224` and pulling closed eyelids upward into pupil-like horizontal ovals.
- **Controlled Before/After Crop Comparison (identical frames, identical model weights `MRL_fineTuned.tflite`):**
  - **NTHU Overall (`n=1,464`):** `pad15_AND`: Prec `89.22%`, **Rec `13.89%`**, **F1 `24.04%`**, FPR `1.36%` -> `sq18_AND`: Prec `82.04%`, **Rec `35.57%` (+21.68 pp)**, **F1 `49.63%`** -> `sq18_AVG`: Prec `72.09%`, **Rec `40.61%` (+26.72 pp)**, **F1 `51.95%`**. Adding yawn (`MAR > 0.60`): **Rec `41.68%`, F1 `52.96%`**.
  - **UTA-RLDD/test (`n=907`):** `pad15_AND`: Prec `100.0%`, **Rec `10.64%`**, **F1 `19.24%`** -> `sq18_AND`: Prec `100.0%`, **Rec `20.40%`**, **F1 `33.89%`** -> `sq18_AVG`: Prec `100.0%`, **Rec `24.83%`**, **F1 `39.79%`**, **FPR `0.0%`** (`0` false positives across 456 active frames!).
  - **NTHU Subject `006`:** Recall improves from **`0.0%` (`0/162`)** to **`18.52%` (`sq18_AND`)** and **`24.69%` (`sq18_AVG`)**.
  - **Visually Closed Drowsy Subset (`EAR <= 0.18`):** NTHU `pad15_AND` = `34.88%` (`90/258`) vs `sq18_AVG` = **`96.12%` (`248/258`)**; UTA `pad15_AND` = `29.41%` (`35/119`) vs `sq18_AVG` = **`81.51%` (`97/119`, `100.0%` precision)**.

### Task 2: Early-Exit Threshold Sweep (`sq18_AVG`)
Sweeping `t_open` over `{0.20, 0.24, 0.26, 0.28, 0.30, 0.33, 0.36, 999.0 (Always-On)}`:
- On **NTHU**: Always-On (`100%` CNN) achieves Rec `40.61%`, F1 `51.95%`, FPR `12.73%`. At **`t_open = 0.28`**, CNN usage drops to **`60.72%`** with **identical `40.61%` recall** and slightly higher precision (`72.88%` vs `72.09%`, F1 `52.16%`). At **`t_open = 0.26`**, CNN usage drops to **`50.34%`** with F1 **`52.26%`** and Recall **`40.61%`**. Even `t_open = 0.24` (`39.55%` CNN) maintains Rec `40.46%` / F1 `52.11%`.
- On **UTA**: Always-On achieves Rec `24.83%` / F1 `39.79%`. At `t_open = 0.28` (`67.70%` CNN) and `0.26` (`55.35%` CNN), recall is **`24.61%`** (only 1 frame difference) at `100.0%` precision.
- **Finding:** On open-eye frames (`EAR > 0.28`, `n=575` NTHU / `n=293` UTA), CNN predicts **`0.0%` TP recall** on both datasets (`0/123` NTHU, `0/10` UTA), proving that geometry-guided early-exit preserves full eye-closure sensitivity while cutting inference load by **32–50%**.

### Task 3: Calibration Audit (Post-5s NTHU Frames, `n=1,368`)
- `fixed_0.28`: Prec `75.35%`, Rec `40.74%`, F1 `52.88%`, FPR `12.17%`, CNN `62.28%`.
- `old_mean_std` (`ear > 0.18, mean - 1.8*std, clip [0.20, 0.35]`): Prec `75.28%`, Rec `40.58%`, F1 **`52.74%`** (`-0.14 pp` worse than no calibration).
- `robust_mad` (`ear > 0.10, median - 1.5*MAD, clip [0.14, 0.34]`): Prec **`80.06%`** (`+4.78 pp`), Rec `40.58%`, F1 **`53.86%`** (`+1.12 pp`), FPR **`9.23%`** (`-2.94 pp`).

### Task 4: Head-Pose (`solvePnP`) Audit
- `HeadPoseEstimator` rotation math verified exact (`0.00°` error on synthetic 3D-projected neutral, `-20°` nod, `-30°` yaw, and combined poses; the `Roll=180` warning in `test/head_pose_test.py` stemmed from mock 2D coordinates).
- However, NTHU subjects sit with neutral upward pitch (`001: +6.22°`, `002: +7.89°`, `005: +11.41°`, `006: +5.28°`) and camera offset yaw (`-23.2°` to `-35.1°`). A fixed `nod_pitch_thresh = -12.0°` therefore requires `-23.4°` downward rotation for subject `005` instead of `-12°`. Recording calibrated `baseline_pitch` during warmup enables camera-tilt-invariant relative nodding.

### Task 5: Sunglasses / Occlusion False Triggers
- On unoccluded `UTA-RLDD/test`, single-frame occlusion triggers **`136 / 907 (14.99%)`** frames (`48` active, `88` fatigue), with `eye_mean median = 44.8`, `face_skin_mean median = 91.77`, and **`eye_face_ratio median = 0.512`** (`p05` across all 907 UTA frames = `0.424`; NTHU glasses `p10 = 0.562`, `med = 0.732`).
- Requiring periocular darkening relative to facial cheek/forehead skin (`eye_face_ratio < 0.40` alongside crop darkness/low-variance cues) cuts unoccluded false occlusion rate from **`14.99% (136)` -> `0.11% (1)`** on UTA-RLDD/test and **`0.55% (8)` -> `0.07% (1)`** on NTHU-DDD.

### Task 6: Temporal State Machine Audit
- `DrowsinessDetector` currently requires `eye_closed_threshold (2.0s)` **followed by** `drowsiness_duration (1.5s)`, delaying first alert to **`3.567s`** for continuous eye closure (`4.567s` for yawning) in synthetic 30 FPS testing.
- Introducing even **two 1-frame `False` glitches** inside a `4.9s` continuous closure completely prevents alert generation (`max_drowsy_timer_reached_s = 0.033s`) due to unconditional timer zeroing.

### Task 7: MRL Subject-Independent Generalization Check
- Partitioning all 37 MRL subjects cleanly (`s0001–s0025` train `n=6,227`, `s0026–s0031` val `n=1,605`, `s0032–s0037` unseen test `n=1,586`):
  - **Original leaked model (`MRL_fineTuned.tflite`):** `96.22%` Acc, `95.47%` F1 (`s0032–s0037` subjects were seen in original training).
  - **Subject-independent linear-head EfficientNet-B0 (`MRL_subject_indep`):** **`92.31%` Acc, `90.17%` Prec, `92.27%` Rec, `91.21%` F1** on completely unseen drivers.
- **Implication:** Original MRL split metrics (`98.76%` val / test) contain `~4–6 pp` optimistic subject-overlap bias, though EfficientNet-B0 features strongly transfer across unseen drivers (`92.31%`).
