# Final Research & Publication Readiness Recommendation

**Audit Date:** December 3, 2026  
**Codebase State:** Post-Phase 3 Optimization (`main.py`, `src/*`, `evaluation/*`, `test/*`)  
**Complete Evidence Files:**  
- [`final_ablation_results.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_ablation_results.csv)  
- [`final_metrics.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_metrics.json)  
- [`statistical_tests.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/statistical_tests.json)  
- [`mrl_subject_independent_results.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/mrl_subject_independent_results.json)

---

## Executive Publication Verdict

- **IEEE Conference Paper (e.g., IEEE IV / ITSC / ICIP Workshop / Region-10 Symposium):** **CONDITIONALLY READY AFTER FIXES — ACCEPTABLE AS A SYSTEMS & EFFICIENCY PAPER**, *provided* the manuscript strictly scopes claims to what was measured empirically (early-exit efficiency, TFLite deployment speedup, crop aspect-ratio restoration, false-occlusion specificity on clear glasses / dim lighting, and cross-driver eye-state transfer) and reports frame-level vs. temporal-event caveats transparently.
- **Full IEEE Journal (e.g., IEEE T-ITS / T-IV / TIM):** **NOT YET READY WITHOUT TWO ADDITIONAL DATASETS** — specifically: (1) continuous full-length `.mp4/.avi` driving videos with temporal event onset/offset labels (`FA/hr`, `Detection Delay`, `Event Recall`), and (2) real dark-sunglasses driving clips (to replace simulated transmittance + clear-glasses specificity with measured sunglasses recall).

---

## Strict 11-Point IEEE Reviewer Evaluation

### 1. Does EfficientNetB0 remain justified?
**Yes, with clear efficiency bounds.** On full `MRL data/test` (`n=16,970`), `MRL_fineTuned.tflite` (`4.49 MB` vs. `41.46 MB` Keras) reaches **`99.06%` accuracy (`99.04%` F1, `0.69%` FPR)** vs. **`99.07%` (`99.06%` F1)** in Keras (`0.01 pp` conversion loss), reduces isolated peak RAM by **`37.2%` (`724.8 MB -> 454.9 MB`)**, and delivers **`1.87x` mean (`2.95x` P95)** single-eye CPU speedup (`388.85 ms -> 207.61 ms`). Paired with aspect-ratio-preserving square crops, it achieves **`96.12%` recall** on closed eyes (`EAR <= 0.18`) in unseen `NTHU-DDD` subjects and **`92.31%` accuracy** under strict zero-overlap subject splits (`s0032–s0037`). However, CPU latency per CNN call (`~200 ms` unbatched single-thread) shows why **early-exit gating + XNNPACK multi-threading** (`22.3 ms/img` batched) are mandatory for real-time CPU operation.

### 2. Does geometry-guided early-exit improve efficiency without excessive accuracy loss?
**Yes — decisively proven on both benchmarks with statistical significance.**
- **Full `NTHU-DDD` (`18,000` frames / `16,756` scored):** Early-Exit (`Config B`) cuts CNN invocations by **`25.79%`** (`100.0% -> 74.21%`) while **increasing F1 (`53.15% -> 53.35%`) and Precision (`68.86% -> 69.58%`)** and preserving Recall (`43.28% -> 43.27%`). McNemar's test shows `Config B` significantly *improves* net frame correctness over `Always-On Config A` (`59` gains vs. `1` loss, $\chi^2_{cc} = 54.150, p = 1.06 \times 10^{-16}$) by filtering open-eye CNN false alarms. Combining Early-Exit + Calibration + Pose (`Config D/E`) skips **`38.30%`** of CNN calls across all `18,000` frames (`+2.19 pp` Precision, `-2.67 pp` FPR vs. A).
- **Full `UTA-RLDD/test` (`n=909`):** `Config B` skips **`32.41%`** of CNN calls with **zero prediction differences** (`McNemar p = 1.0`, identical `100.0% Prec / 24.94% Rec / 39.93% F1`), cutting end-to-end TFLite latency from `156.54 ms -> 100.65 ms` (`6.39 -> 9.94 FPS`).

### 3. Does personalized calibration improve cross-subject performance?
**Yes, after replacing `mean - 1.8*std` (`ear > 0.18`) with Median/MAD (`ear > 0.10`).** In Phase 2 (`n=1,368`), the original `old_mean_std` calibrator slightly degraded F1 vs. fixed `0.28` (`52.74%` vs. `52.88%`) because `ear > 0.18` pruned alert frames of narrow-eyed drivers (`Subject 005`: median `0.254`). Switching to `median - 1.5*MAD` raised Precision **`75.28% -> 80.06%`** and cut FPR **`12.17% -> 9.23%`**. Across ALL `16,756` post-5s NTHU frames (`Config C vs B`), calibration reduced CNN invocations by another **`11.08 pp` (`74.21% -> 63.13%`)**, lifted Accuracy (`59.41% -> 59.78%`) and Precision (`69.58% -> 70.95%`), and cut FPR (`21.91% -> 20.10%`). Note: it trades `-0.87 pp` recall (`43.27% -> 42.40%`) on half-lidded eyes near threshold; calibration only benefits multi-frame streams (disabled cleanly on static `UTA-RLDD`).

### 4. Does 3D pose compensation (`solvePnP`) reduce false positives?
**Moderately on NTHU-DDD, strongly on pitch-down regimes (`< -10°`).** Adding `solvePnP` pitch compensation + calibrated `baseline_pitch` (`Config D vs C` on `16,756` NTHU frames) further lowers CNN invocations **`63.13% -> 61.70%`** (`-1.43 pp`), drops FPR (`20.10% -> 20.00%`), and lifts Precision (`70.95% -> 71.05%`) at identical Recall (`42.40%`). The gain is modest overall only because NTHU has relatively few steep downward-pitch alert frames (`n=34` with `pitch < -10°`, where alert EAR drops to `0.165` vs. `0.284` frontal). Calibrating neutral `baseline_pitch` also prevents false/missed nod alerts under elevated/depressed camera mounts (`005` baseline `+11.41°`).

### 5. Does occlusion detection work cleanly without breaking normal driving?
**Yes after Phase 3; failed before Phase 3.** Before Phase 3, crop-only photometric thresholds falsely flagged **`14.99%–18.0%`** of unoccluded dim-cabin `UTA-RLDD/test` frames, tanking Recall from `26% -> 16%`. After adding **facial-skin-luminance normalization (`eye_mean / face_skin_mean < 0.42`)**, false occlusion dropped to **`0.00%` (`0/909`)** on `UTA-RLDD/test` and **`0.00%`** across all **`10,026`** clear prescription-glasses frames in `NTHU-DDD`.

### 6. Do we have real occlusion ground truth or only synthetic/proxy evidence?
**Only proxy specificity (clear glasses + dim cabin) and synthetic lens transmittance (`60/60` at `tau=0.20–0.25`) — NO real dark-sunglasses ground truth exists locally.** NTHU `"glasses"` consists exclusively of transparent prescription lenses, and MRL `"glasses=1"` under NIR also shows transparent frames (`98.90%` accuracy). Real tinted sunglasses occlusion recall MUST be stated as **not empirically evaluated on real videos** (supported only by synthetic transmittance tests and temporal fallback unit tests).

### 7. Is MRL subject-independent?
**No — the standard on-disk split overlaps all 37 subjects across train, val, and test.** Evaluating the original model yields `99.06%` on `data/test` (`16,970` images) and `96.22%` on `s0032–s0037` (`1,586` samples). When re-trained strictly disjoint (`s0001–s0025` train, `s0026–s0031` val, `s0032–s0037` unseen test), generalization remains strong at **`92.31%` accuracy / `91.21%` F1 / `92.27%` recall**, quantifying a **`3.91 pp`** optimistic leakage inflation in naive MRL splits. Both figures should be reported honestly.

### 8. Are NTHU-DDD and UTA-RLDD valid for temporal drowsiness evaluation?
**No — neither local dataset supports continuous temporal event evaluation.** Local `NTHU-DDD` consists of `18,000` subsampled `.jpg` keyframes with frame-index gaps of `1–32` frames (up to `1.067s` at `30 FPS`), plus clip-level folder labels rather than eye-state/event onset timestamps. Local `UTA-RLDD` consists of `11,787` unordered static `.jpg` frames overlapping subject filename prefixes across splits. Therefore, `False Alarms/hour`, `Mean Detection Delay`, and `Event Recall` MUST remain **`N/A`** (and synthetic temporal probe tests clearly labeled as synthetic). Notice also that `Config F/G` cuts NTHU frame-level FPR by `~4x` (`20.00% -> 5.10%`) while lowering frame recall (`42.40% -> 9.15%`) precisely because the `2.0s + 1.5s = 3.5s` temporal timer rejects short transitions and `.jpg` keyframe gaps.

### 9. What are the strongest valid scientific claims?
1. **Cross-Domain Crop Aspect-Ratio Mismatch Discovery & Fix:** Restoring aspect-ratio-preserving square eye ROIs (`1.8x` inter-canthal width) resolves vertical eyelid stretching, boosting closed-eye (`EAR <= 0.18`) CNN recall from **`34.88% -> 96.12%`** (NTHU) and **`29.41% -> 81.51%`** (UTA-RLDD) at `100%` precision without retraining.
2. **Provable Early-Exit Compute Reduction with Zero Sensitivity Loss:** Geometry gating reduces CNN calls by **`25.79%–38.30%`** across `18,000` NTHU frames (`McNemar p = 1.06e-16` net gain vs. Always-On) and **`32.41%`** across `909` UTA frames (`0` lost detections).
3. **Skin-Normalized Photometric Occlusion Specificity:** Comparing periocular luminance against non-ocular cheek/forehead skin eliminates dim-cabin false triggers (`14.99% -> 0.00%` on UTA) and maintains `0.00%` false occlusion across `10,026` clear-glasses NTHU frames.
4. **Lightweight CPU Edge Deployment:** TFLite conversion shrinks model footprint **`9.2x`** (`41.46 MB -> 4.49 MB`), peak RAM **`37.2%`** (`724.8 -> 454.9 MB`), and reaches **`99.06%`** (`0.01 pp` fidelity loss vs. Keras) and `9.64–23.39 FPS` end-to-end CPU throughput.
5. **Subject-Independent MRL Rigor:** Disjoint 37-subject partitioning quantifies `+3.91 pp` leakage inflation while confirming `92.31%` unseen-driver eye-state accuracy.

### 10. Which claims MUST NOT be made?
- Do **NOT** claim `99%` overall driver drowsiness accuracy on NTHU-DDD or UTA-RLDD (`99.06%` is single-eye state classification on within-subject MRL; clip-labeled NTHU frame F1 is `53.35%` [Config B] / `53.11%` [Config E] and `UTA-RLDD/test` is `39.93%` F1 at `100%` precision).
- Do **NOT** claim `30+ FPS` sustained CPU throughput when MediaPipe + CNN executes; cite exact measured CPU numbers (`~10–23 FPS` average depending on skip rate and hardware/threading, `1.34 FPS` baseline Keras `A`).
- Do **NOT** report `False Alarms/hour`, `Detection Delay`, or `Event Recall` on `.jpg` datasets, nor equate clear NTHU eyeglasses with dark sunglasses occlusion.

### 11. Concrete Roadmap Before Journal Submission
1. Evaluate `Config F/G` on original continuous **`.avi`/`.mp4` NTHU-DDD and YawDD** videos with frame-accurate onset/offset ground-truth timestamps (`FA/hr`, `Event Recall`, `Detection Delay`).
2. Record or curate **20–30 real dark-sunglasses driving clips** (Cat 2/3 polarized/tinted lenses across day/night cabin lighting) to benchmark real occlusion `Precision/Recall` and occluded head-nod/yawn `Event Recall`.
3. Evaluate reducing additive temporal lag (`2.0s + 1.5s = 3.5s` -> unified `2.0s` sustained closure with hysteresis) on true continuous driving videos to optimize the `Detection Delay` vs. `FA/hr` Pareto curve.
