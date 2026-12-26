# Statistical Reliability & Cluster Dependence Review (`evaluation/final_audit/statistical_reliability_review.md`)

**Objective:** Audit whether treating sequential/multi-subject frames as i.i.d. observations distorted confidence intervals and paired tests, quantify temporal autocorrelation, recompute sequence-clustered ($K=27$) and subject-clustered ($K=4$) 95% confidence intervals, and inspect per-subject heterogeneity across NTHU-DDD (`16,756` scored frames) and UTA-RLDD (`909` test / `1,824` val).

---

## 1. Violation of the i.i.d. Assumption in Frame-Level Bootstrap

In [`statistical_tests.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/statistical_tests.json), the original frame-level bootstrap drew $n=16{,}756$ frames uniformly with replacement.
- **Measured Lag-1 Autocorrelation (`prepub_forensics.json`):** Within the 27 NTHU-DDD sequences, frame-level correctness ($y_{\text{pred}, t} = y_{\text{true}, t}$) exhibits a mean lag-1 autocorrelation of **$r_1 = 0.719$**.
- **Impact:** Adjacent keyframes belong to the same physical eye closure, blink, yawn, or alert interval on the same subject. Treating 16,756 strongly autocorrelated frames ($r_1 = 0.719$) as 16,756 independent samples inflates the effective sample size ($N_{\text{eff}}$) roughly 6–10x and produces **artificially narrow 95% CIs ($\pm 0.9\text{–}1.2\text{ pp}$)** that should **not** be reported as cross-subject uncertainty.

---

## 2. Frame-Level i.i.d. vs. Sequence-Clustered ($K=27$) vs. Subject-Clustered ($K=4$) 95% CIs (NTHU-DDD)

Data source: [`prepub_forensics.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/prepub_forensics.json) (`B=2,000` cluster resamples) vs. [`statistical_tests.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/statistical_tests.json).

| Config | Metric | Point (%) | Frame i.i.d. 95% CI *(too narrow)* | Sequence-Clustered ($K=27$) 95% CI | Subject-Clustered ($K=4$) 95% CI |
|---|---|---:|---|---|---|
| **A (Always-On)** | Precision | `68.86` | `[67.69, 70.11]` | **`[45.38, 89.92]`** | `[62.77, 82.63]` |
| **A (Always-On)** | Recall | `43.28` | `[42.29, 44.32]` | **`[34.48, 52.31]`** | `[28.76, 57.01]` |
| **A (Always-On)** | F1-Score | `53.15` | `[52.20, 54.14]` | **`[41.99, 62.45]`** | `[42.46, 60.11]` |
| **A (Always-On)** | FPR | `22.67` | `[21.76, 23.53]` | **`[8.86, 38.70]`** | `[5.98, 45.58]` |
| **B (Early-Exit)** | Precision / F1 | `69.58` / `53.35` | `[68.43, 70.76]` / `[52.41, 54.36]` | **`[48.66, 89.43]`** / **`[42.49, 62.38]`** | — |
| **D/E (Calib+Pose+Occ)** | Precision | `71.05` | `[69.88, 72.25]` | **`[50.57, 91.00]`** | `[64.79, 83.72]` |
| **D/E (Calib+Pose+Occ)** | Recall | `42.40` | `[41.37, 43.41]` | **`[35.02, 50.17]`** | `[29.01, 54.43]` |
| **D/E (Calib+Pose+Occ)** | F1-Score | `53.11` | `[52.12, 54.11]` | **`[42.92, 61.64]`** | `[42.90, 59.53]` |
| **D/E (Calib+Pose+Occ)** | FPR | `20.00` | `[19.13, 20.85]` | **`[7.65, 33.77]`** | `[5.58, 39.66]` |
| **G (Temporal TFLite)** | Precision / Recall / FPR | `67.51` / `9.15` / `5.10` | `[64.96, 70.12]` / `[8.56, 9.74]` / `[4.63, 5.55]` | **`[36.73, 100.0]`** / **`[5.98, 12.19]`** / **`[0.00, 11.78]`** | `[56.39, 100.0]` / `[5.12, 12.49]` / `[0.00, 12.55]` |

**Key Takeaway:** Sequence-clustered CIs are roughly **9–15x wider** than naive i.i.d. frame CIs (`F1` span `18.7 pp` vs `2.0 pp`), and with only `K=4` subjects on NTHU-DDD, cross-subject recall spans `[29.0%, 54.4%]` and FPR spans `[5.6%, 39.7%]`. Both the point estimates AND sequence-clustered ($K=27$) uncertainty bounds must be reported together in the paper.

---

## 3. Per-Subject Heterogeneity on NTHU-DDD (`16,756` Scored Frames)

| Subject | Scored Frames | Glasses | Config A (Prec / Rec / F1 / FPR) | Config D/E (Prec / Rec / F1 / FPR) | Config G Temporal (Prec / Rec / FPR) |
|---|---:|---|---|---|---|
| **001** | `4,883` | Yes | `83.64% / 29.24% / 43.33% / 5.83%` | `84.63% / 29.48% / 43.73% / 5.46%` | **`100.0% / 8.76% / 0.00%`** |
| **002** | `4,615` | No | `76.03% / 36.82% / 49.62% / 14.33%` | `78.15% / 38.00% / 51.13% / 13.12%` | `76.92% / 4.71% / 1.74%` |
| **005** | `5,559` | Mix | `62.01% / 62.24% / 62.13% / 55.03%` | `63.98% / 58.68% / 61.21% / 47.69%` | `55.06% / 13.43% / 15.82%` |
| **006** | `1,699` | Yes | `72.48% / 27.06% / 39.41% / 7.04%` | `74.41% / 27.35% / 40.00% / 6.45%` | **`100.0% / 6.66% / 0.00%`** |

**Critical Statistical Observation:**
1. **Subject `005` (`n=5,559`) accounts for `69.9%` (`1,085/1,553`) of all Config D/E false positives and `90.9%` (`360/396`) of all Config G false positives!** Subject `005` has naturally narrow eyes (`alert EAR med = 0.254`), `-35.1°` yaw, and `+11.4°` upward camera tilt — causing calibration (`D/E`) to improve Subject `005`'s FPR (`55.03% -> 47.69%`), yet leaving `005` much noisier than Subjects `001, 002, 006` (whose Config G FPR is `0.00%–1.74%`).
2. **Paired McNemar Test Caveat:** Frame-level McNemar (`A vs B`: `b=1, c=59`, $p=1.06\times 10^{-16}$; `E vs G`: $p=2.83\times 10^{-173}$) assumes discordant errors across frames are independent. While `59 vs 1` discordant predictions for `B vs A` is directionally unmistakable (early exit almost never flips a true positive while suppressing 59 false eye-CNN calls), $p$-values on correlated video streams reflect *within-benchmark paired agreement* rather than population inference across unseen drivers (where `K=4` subjects is the true clustering unit).
3. **UTA-RLDD (`test n=909` & `val n=1,824`):** Lacks subject IDs in extracted filenames (prefixes overlap across train/val/test), so frame-level CIs (`UTA-RLDD/test F1: 39.93% [34.67%, 44.90%]`, `val F1: 39.82%`) must explicitly note unknown cluster structure, though near-identical recall across disjoint `val` (`24.89%`) and `test` (`24.94%`) confirms internal consistency.
4. **MRL Eye Dataset (`test n=16,970`):** All 37 subjects overlap across train/val/test (`99.06%` accuracy), so the **subject-independent evaluation (`s0032–s0037` unseen: `92.31%` Acc, `91.21%` F1)** is the statistically valid estimate of unseen-driver eye classification generalization.
