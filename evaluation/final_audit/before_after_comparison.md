# Before vs. After Optimization Comparison

All comparisons below compare the pre-audit system (`backup-pre-final-audit`, commit `b20ff8d`: fixed `padding=15` rectangular crops, strict bilateral `AND`, global-only occlusion threshold, `mean - 1.8*std` `ear > 0.18` calibration, zero glitch grace) against the upgraded Phase 3 system (`1.8x` proportional square crops, `(pL+pR)/2 >= 0.50 & min >= 0.25` fusion, facial-skin-normalized occlusion gate, Median/MAD + baseline pitch calibration, `0.20s` glitch hysteresis) on **identical frames and identical `MRL_fineTuned` model weights**.

---

## 1. End-to-End Identical-Sample Sanity Benchmark (`NTHU-DDD` 477 Scored Frames, `UTA-RLDD/test` 100 Frames)

**Sources:**  
- Before: [`output/evaluation_sanity_audited/ablation_summary.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/output/evaluation_sanity_audited/ablation_summary.csv)  
- After: [`evaluation/final_audit/before_after_sanity/ablation_summary.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/before_after_sanity/ablation_summary.csv)

### 1.1 `UTA-RLDD/test` Static Benchmark (`n=100`: 50 active, 50 fatigue)
| Config | Metric | BEFORE Fix | AFTER Fix | Delta |
|---|---|---:|---:|---:|
| **A (Always-On CNN, Keras)** | Precision / Recall / F1 | `100.0% / 26.00% / 41.27%` | `100.0% / 54.00% / 70.13%` | **+28.00 pp Rec / +28.86 pp F1** |
| **B–D (Early-Exit, Keras)** | Precision / Recall / F1 | `100.0% / 26.00% / 41.27%` | `100.0% / 54.00% / 70.13%` | **+28.00 pp Rec / +28.86 pp F1** |
| **E–F (+ Occlusion / Temporal)** | Precision / Recall / F1 | `100.0% / 16.00% / 27.59%` | `100.0% / 54.00% / 70.13%` | **+38.00 pp Rec / +42.54 pp F1** |
| **E–G False Occlusion Rate** | Unoccluded UTA-RLDD | `18.00%` | **`0.00%`** | **-18.00 pp (100% eliminated)** |
| **G (TFLite-XNNPACK)** | Precision / Recall / F1 | `100.0% / 16.00% / 27.59%` | `100.0% / 50.00% / 66.67%` | **+34.00 pp Rec / +39.08 pp F1** |
| **G vs A Speedup (UTA)** | End-to-End Avg Latency | `407.55 ms -> 147.18 ms` | `771.08 ms -> 126.23 ms` (`6.11x`) | Real-time edge speedup |

### 1.2 `NTHU-DDD` Identical Sanity Subset (`001_glasses_sleepyCombination` + `001_glasses_nonsleepyCombination`, `477` Post-5s Scored Frames / `563` Total)
| Config | Metric | BEFORE Fix | AFTER Fix | Delta |
|---|---|---:|---:|---:|
| **A–E (Frame-Level)** | True Positives / False Negatives | `10 / 109` | `19 / 100` | **`+90%` TPs recovered** |
| **A–E (Frame-Level)** | Recall (%) / F1 (%) | `8.40% / 14.71%` | **`15.97% / 24.05%`** | **+7.57 pp Rec / +9.34 pp F1** |
| **B (Early-Exit vs A)** | CNN Invocation (%) | `19.82%` (`80.18%` skip) | `19.82%` (`80.18%` skip) | Identical F1 to Always-On A |
| **F–G (Temporal Filter)** | FPR (%) / Clear-Glasses False Occ | `0.00% / 0.00%` | `0.00% / 0.00%` | Zero false alarms in 35s alert clip |

---

## 2. Isolated Algorithmic Verification (`Phase 2`, `1,464` Multi-Subject NTHU + `907` Full UTA-RLDD/test)

**Sources:** [`phase2_summary.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/phase2_summary.json), [`phase2_deep_analysis.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/phase2_deep_analysis.json)

| Dataset / Eye Regime | Metric | `pad=15` + `AND` (Before) | `sq1.8x` + `AND` | `sq1.8x` + `AVG` (Soft) | Net Improvement |
|---|---|---:|---:|---:|---|
| **NTHU Physically Closed (`EAR<=0.18`, `n=357`)** | Recall / F1 | `34.88% / 50.28%` | — | **`96.12% / 85.37%`** | **+61.24 pp Rec / +35.09 pp F1** |
| **UTA Physically Closed (`EAR<=0.18`, `n=119`)** | Recall / F1 | `29.41% / 45.45%` | — | **`81.51% / 89.81%`** | **+52.10 pp Rec / +44.36 pp F1** (`100%` Prec) |
| **NTHU Multi-Subject All (`n=1,464`)** | Recall / F1 | `13.89% / 24.04%` | `35.57% / 49.63%` | `40.61% / 51.95%` (`AVG_soft: 38.93% / 51.72%`) | **~2.8x Recall, >2.1x F1** |
| **NTHU Subject `006` (`n=387`)** | Recall / F1 | **`0.00% / 0.00%`** | `18.52% / 29.27%` | `24.69% / 35.87%` | Complete blind-spot elimination |
| **UTA-RLDD/test Complete (`n=907`)** | Recall / F1 | `10.64% / 19.24%` | `20.40% / 33.89%` | `24.83% / 39.79%` (`AVG_soft: 24.94% / 39.93%` w/ yawn) | **+14.30 pp Rec / +20.69 pp F1** at **`100.0%` Prec** |

---

## 3. Component-Level Upgrades (Calibration, Occlusion, & Temporal Hysteresis)

| Module | Before | After | Measured Gain |
|---|---|---|---|
| **Calibration (`phase2_deep_analysis.json` Task 3, `n=1,368` post-5s)** | `mean - 1.8*std`, `ear > 0.18`, `[0.20, 0.35]` -> `Prec 75.28%, F1 52.74%, FPR 12.17%` | `median - 1.5*MAD`, `ear > 0.10`, `[0.15, 0.35]`, + `baseline_pitch` -> `Prec 80.06%, F1 53.86%, FPR 9.23%` | **+4.78 pp Prec, -2.94 pp FPR, +1.12 pp F1** (and **-11.08 pp CNN** & **-1.81 pp FPR** across Full 18k `C vs B`) |
| **Occlusion (`uta_mrl_full`, `n=909`; `full_nthu_18k`, `n=18k`)** | Unnormalized crop luminance -> `14.99%` (`136/907`) UTA false triggers | Facial-skin-normalized (`eye/skin < 0.42`) -> **`0.00%`** UTA false triggers, **`0.00%`** NTHU clear-glasses false triggers | Preserves **`60/60 (100%)`** simulated dark sunglasses recall while eliminating dim-cabin FPs |
| **Temporal Hysteresis (`temporal_probe.py`)** | `total_closed_4p9s_with_2_glitches_alerted: false` (`max 0.033s`) | `total_closed_4p9s_with_2_glitches_alerted: true` (`max 2.967s`), `0` false alarms over `15s` normal blinks | Immune to 1–2 frame CNN/landmark flicker |
