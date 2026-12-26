# Final Corrected Evaluation Protocol (`evaluation/final_audit/final_evaluation_protocol.md`)

**Status:** Core codebase (`main.py`, `src/*`) **FROZEN** — zero architectural edits made during this protocol correction.  
**Verification Sources:** [`protocol_verification_summary.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/protocol_verification_summary.json), [`corrected_results_and_discussion_tables.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/corrected_results_and_discussion_tables.csv), [`prepub_forensics.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/prepub_forensics.json), [`final_metrics.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_metrics.json), [`temporal_probe_results.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/temporal_probe_results.json).

---

## 1. Ground-Truth Proxy Audit (`EAR <= 0.18` Verification)

Direct on-disk inspection of `data/NTHU-DDD` (`18,000` `.jpg` images, `0` external annotation files) and `data/UTA-RLDD` (`11,787` `.jpg` images + `train.txt`/`val.txt`/`test.txt` image-class lists) confirms that **neither NTHU-DDD nor UTA-RLDD contains independent human-annotated frame-by-frame open/closed eye ground truth** on disk.

Consequently, **all three previously reported "closed-eye" percentages use `EAR <= 0.18` as a geometric proxy combined with clip/video folder labels**, NOT independent human eye-state annotations:

| Reported Figure | Source Scope | `EAR <= 0.18` Sample Breakdown | Correct Scientific Classification |
|---|---|---|---|
| **`96.12%` (`248/258`)** | NTHU Phase 2 (`n=1,464`, 8 seqs, stride=4) | `357` total `EAR<=0.18`: `258` in `drowsy` clips (`248` CNN Sleepy = `96.12%`) + `99` in `notdrowsy` blinks (`75` CNN Sleepy = `75.76%`). Overall proxy agreement: **`90.48%` (`323/357`)**. | **Agreement with EAR-derived eye-state proxy (`EAR<=0.18`)**, *NOT* independent eye-state accuracy. |
| **`85.47%` (`3,554/4,158`)** | NTHU Full 18k (`n=16,756` post-5s, 27 seqs) | `5,907` total `EAR<=0.18`: `4,158` in `drowsy` clips (`3,554` = `85.47%`) + `1,749` in `notdrowsy` natural blinks (`1,308` = `74.79%`). Overall proxy agreement: **`82.31%` (`4,862/5,907`)**. | **Agreement with EAR-derived eye-state proxy (`EAR<=0.18`)**, *NOT* independent eye-state accuracy. |
| **`81.51%` (`97/119`)** | `UTA-RLDD/test` (`n=907` faces / `909` total) | `119` total `EAR<=0.18`: `119` in `fatigue`, `0` in `active` (`97/119 = 81.51%`). | **Agreement with EAR-derived eye-state proxy (`EAR<=0.18`)**, *NOT* independent eye-state accuracy. |
| **`75.67%` (`199/263`)** | `UTA-RLDD/val` (`n=1,823` faces / `1,824` total) | `264` total `EAR<=0.18`: `263` in `fatigue` (`199 = 75.67%`) + `1` in `active` (`image_7830.jpg`, `EAR=0.0259`, CNN Sleepy). Overall: **`75.76%` (`200/264`)**. | **Agreement with EAR-derived eye-state proxy (`EAR<=0.18`)**, *NOT* independent eye-state accuracy. |

**True Human-Annotated Eye-State Ground Truth (`MRL Eye Dataset` Only):**  
Only **MRL Eye Dataset** provides human-labeled eye-crop ground truth (`awake` vs. `sleepy`):
- **Within-subject test (`data/test`, `n=16,970`):** **`99.06%` Acc / `98.80%` Rec / `99.04%` F1 / `0.69%` FPR** (TFLite-XNNPACK); **`99.07%` Acc / `98.96%` Rec / `99.06%` F1** (Keras).
- **Subject-independent test (`s0032–s0037` unseen 6 subjects, `n=1,586`):** **`92.31%` Acc / `92.27%` Rec / `91.21%` F1 / `7.67%` FPR**.

---

## 2. Three-Track Evaluation Separation

All experimental claims in the paper are strictly separated into three non-conflatable evaluation tracks inside [`corrected_results_and_discussion_tables.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/corrected_results_and_discussion_tables.csv):

### Track 1 — Eye-State Classification
* **Valid Primary Benchmarks (Human Eye GT):** MRL `data/test` (`16,970`, within-subject) and MRL `s0032–s0037` (`1,586`, strictly unseen subjects).
* **Secondary Diagnostic Proxy (Explicitly Labeled):** Agreement with `EAR <= 0.18` geometric proxy on NTHU Phase 2 (`96.12%`), Full NTHU 18k (`85.47%` drowsy / `82.31%` overall), UTA-test (`81.51%`), and UTA-val (`75.67%`).

### Track 2 — Frame-Level System Pipeline vs. Behavior Labels (Configs `EAR_ONLY`, `A–E`)
* **Datasets & Granularity Limit:** NTHU-DDD (`16,756` post-5s frames across `27` sequence folders / `4` subjects) uses **sequence/clip-level behavioral labels** (`drowsy` vs. `notdrowsy`); `UTA-RLDD` (`val` `1,824` & `test` `909`) uses **video-level behavioral labels** (`fatigue` vs. `active`). Neither provides frame-by-frame ocular closure labels.
* **Why Open-Eye `Awake` Predictions Are Scientifically Expected on Drowsy Videos (All FNs Preserved):**
  - Inside a multi-second drowsy clip or 10-minute fatigue video, drivers blink, recover between microsleeps, yawn with open eyes, or nod forward while keeping eyes open or half-lidded.
  - Because `EyeInference` inspects static eye patches (and `MAR` inspects mouth aperture), a frame-level classifier **correctly predicts `Awake`** whenever eyes are open on that frame, even when the parent video folder is labeled `drowsy` or `fatigue`.
  - Stage-by-stage FN forensics confirms **`88.61%` (`4,589/5,179`)** of NTHU 18k Config D/E FNs (`3b+4d`) and **`91.47%` (`311/340`)** of UTA-test FNs correspond to frames with open/semi-open eyes (`EAR > 0.18` or `avg P(Sleepy) < 0.30`). Preserved unadjusted system recall is **`42.40%`** (`53.11%` F1, `20.00%` FPR, Seq-Cluster 95% CI F1 `[42.92%, 61.64%]`) on NTHU 18k D/E and **`24.94%`** (`100.0%` Prec, `39.93%` F1, `0.00%` FPR) on untouched `UTA-RLDD/test`.

### Track 3 — Temporal Drowsiness Event Detection (Synthetic Unit Tests vs. Sparse `.jpg` Keyframes)
* **Track 3-Unit (Synthetic Unbroken 30 FPS Streams — `test/drowsiness_logic_test.py` & `temporal_probe.py`):** Verifies the state machine deterministically (`2.0s` eye / `3.0s` yawn / `1.2s` nod + `1.5s` confirmation + `0.20s` glitch grace): `3.567 s` unbroken closure alert, `0` false alerts across `15 s` of `0.25 s` normal blinks, immunity to single-frame glitches (`<= 0.20 s`), and occluded fallback alerts (`4.567 s` yawn; `2.567 s` compound nod+yawn).
* **Track 3-Sparse (NTHU-DDD `.jpg` Keyframes — Configs `F` & `G`):** Across `17,973` consecutive frame transitions on disk, frame-index gaps span **`1` to `32` frames** (`median = 3.0 = 100 ms`, `p95 = 10.0 = 333 ms`, `max = 32 = 1.067 s`), and **`14.87%` of transitions exceed the `0.20 s` (`6` frames) glitch-grace tolerance**.
  - On these sparse keyframes, enabling Config `G` reduces frame-level FPR from **`20.00%` to `5.10%`** (`0.00%` on Subjects `001` & `006`) while lowering frame-level recall from `42.40%` to **`9.15%`** (`8,168` FNs preserved unadjusted).
  - **Strict Protocol Rule:** Real-world `False Alarms/hr (FA/hr)`, `Mean Detection Delay (s)`, and `Event Recall (%)` **MUST remain `N/A`** across all extracted `.jpg` and static datasets.

---

## 3. Verified Validation Split Early-Exit Experiment (`UTA-RLDD/val`, `n=1,824`)

Re-executed directly on the `1,824` images of `data/UTA-RLDD/val` (`912` `active`, `912` `fatigue`; `1,823` detected faces), strictly separate from `UTA-RLDD/test` (`909` images) with zero test threshold tuning:

| Rule on Identical `UTA-RLDD/val` (`n=1,824`) | CNN Invocations | TP | FP | TN | FN | Prec % | Rec % | F1 % | FPR % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Early-Exit Default` (`EAR <= 0.28`, `avg>=0.50 & min>=0.25`)** | **`1,210` (`66.34%`)** | **`227`** | **`1`** | `911` | `685` | **`99.56%`** | `24.89%` | **`39.82%`** | **`0.11%`** |
| **`Always-On Inference` (`CNN` on all `1,823` faces, no exit)** | `1,823` (`99.95%`) | `227` | **`3`** | `909` | `685` | `98.70%` | `24.89%` | `39.75%` | `0.33%` |

Exact inspection of all `3` validation False Positives under Always-On:
1. `data\UTA-RLDD\val\active\image_1080_(7).jpg`: `EAR = 0.2805` (`pL=0.6549, pR=0.8908`) $\rightarrow$ **blocked by Early-Exit** (`EAR > 0.28`).
2. `data\UTA-RLDD\val\active\image_900_(5).jpg`: `EAR = 0.2800+` (`> 0.28`, `pL=0.8594, pR=0.9239`) $\rightarrow$ **blocked by Early-Exit** (`EAR > 0.28`).
3. `data\UTA-RLDD\val\active\image_7830.jpg`: `EAR = 0.0259` (`pL=0.9991, pR=0.7010`) $\rightarrow$ shared FP (`EAR <= 0.28`, natural active blink).

**Verified Conclusion:** Using identical samples on `UTA-RLDD/val`, geometry-guided Early-Exit preserves **100% of true positives (`227 = 227`)**, cuts CNN invocations by **`33.61 pp`** (`1,823 -> 1,210`), and reduces false positives **3-fold (`3 -> 1`, `0.33% -> 0.11%` FPR)**.

---

## 4. Implementation Freeze & Readiness Verdict

* **Implementation Freeze:** **YES — Freeze `main.py` and `src/*` immediately.** Unit & integration tests (`test/run_all_tests.py`: **6/6 suites passing**) confirm zero regressions, and validation/test comparisons show that low clip-level frame recall (`42.40%` / `24.94%`) reflects coarse clip/video labeling rather than tunable software thresholds.
* **Sufficiency for Writing Results & Discussion:** **YES — Sufficient to begin writing the Results and Discussion sections immediately for an IEEE conference/systems paper**, provided:
  1. Results are reported across the separated Track 1 / Track 1-Proxy / Track 2 / Track 3 tables in [`corrected_results_and_discussion_tables.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/corrected_results_and_discussion_tables.csv);
  2. Sequence-clustered (`K=27`) 95% CIs (`[42.92%, 61.64%]` F1), lag-1 autocorrelation ($r_1 = 0.719$), and Subject `005` variance (`69.9%` of D/E FPs) are disclosed candidly;
  3. All real-world `FA/hr`, `Detection Delay`, and `Event Recall` cells remain `N/A`, noting unbroken driving videos, additional drivers ($N \ge 15\text{–}30$), and real dark-sunglasses clips as future continuous-video validation work.
