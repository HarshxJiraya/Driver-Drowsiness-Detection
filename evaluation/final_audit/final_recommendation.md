# Final Pre-Publication Recommendation & Freeze Verdict (`evaluation/final_audit/final_recommendation.md`)

**Date:** December 3, 2026  
**Verification Scope:** Pre-publication audit covering recall trace (`NTHU-DDD` 18k & `UTA-RLDD` val/test), metric/latency/plot reconciliation, and cluster-aware statistical reliability (`K=27` sequences, `K=4` subjects, $r_1 = 0.719$).

---

## 1. Explicit Freeze & Publication Decision

**YES — The codebase (`main.py` and `src/*`) is stable enough to FREEZE now for an IEEE Conference / Systems Paper**, and **NO further threshold tuning should be performed**.

### Why Threshold Tuning Must Stop Immediately
- Tracing all `5,179` NTHU-DDD FNs (`Config D/E`) and `340` UTA-RLDD/test FNs proves **`88.6%–90.5%` of missed frames are visually open or semi-open eyes (`EAR > 0.18`, `P(Sleepy) < 0.30`)** inside clip/video-labeled fatigue intervals (where drivers yaw, transition between blinks, or show slow PERCLOS fatigue while looking forward).
- Disjoint validation testing on `UTA-RLDD/val` (`n=1,824`) confirms that widening `t_open` (`0.28 -> 0.32`) or removing early exit gains **`0` true positives** while tripling false positives (`1 -> 3`), and even aggressive `avg >= 0.40` / `OR` gating leaves `~70%` (`638–649 / 912`) of fatigue frames negative while risking asymmetric yaw false alarms.
- Closed-eye detection performance is already saturated cleanly (`96.12%` Phase 2 NTHU, `85.47%` Full 18k NTHU `EAR<=0.18`, `81.51%` UTA-test `EAR<=0.18`, `99.06%` MRL test, `92.31%` MRL strictly unseen subjects), and false-occlusion specificity is `0.00%` across both UTA-RLDD and NTHU clear glasses.

---

## 2. Required Datasets for Any Further Improvement (Beyond IEEE Conference Scope)

Further quantitative improvement on **temporal drowsiness metrics** (`False Alarms/hour`, `Detection Delay`, `Event Recall`) and **occlusion robustness** cannot come from adjusting thresholds on `.jpg` datasets — it **strictly requires**:
1. **Continuous Raw Driving Videos (`.mp4/.avi` at 30 FPS)** with frame-accurate drowsiness event onset/offset annotations (e.g., original continuous `NTHU-DDD` videos, original 30-hour `UTA-RLDD` videos, or `YawDD` videos) — needed so `DrowsinessDetector` (`2.0s` / `1.2s` / `3.0s`) is tested on unbroken timelines instead of `1–32` frame `.jpg` gaps (`up to 1.067 s`).
2. **Additional Subjects ($N \ge 15\text{–}30$)** — NTHU-DDD has only `K=4` subjects with wide subject variance (`FPR 5.5%` vs `47.7%` on Subject `005`), making subject-clustered 95% CIs wide (`[42.9%, 59.5%]` F1).
3. **Real Dark-Sunglasses Driving Clips** — Needed to measure true dark-lens occlusion recall empirically instead of relying solely on synthetic transmittance (`tau=0.20–0.25`) and clear-glasses specificity (`0.00%`).

---

## 3. Guidelines for Freezing Code & Writing the Results and Discussion Sections

When drafting the **Results and Discussion** sections of your IEEE paper from the verified data in [`verified_final_results.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/verified_final_results.csv):
1. **Separate Frame-Level CNN Evaluation vs. Full-System Clip Evaluation:** Clearly distinguish **closed-eye CNN recall** (`96.12%` on Phase 2 NTHU `EAR <= 0.18`; `85.47%` on Full 18k `EAR <= 0.18`; `81.51%` on UTA `EAR <= 0.18`) from **overall frame recall against clip/video folder labels** (`42.40%` on Full NTHU 18k; `24.94%` on `UTA-RLDD/test`), explaining the `~89%` open/semi-open frame ceiling documented in [`final_recall_investigation.md`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_recall_investigation.md).
2. **State Exact CPU Execution Modes:** Report all three verified modes explicitly without mixing them — Native Keras Single-Pair (`744.4 -> 245.5 ms` NTHU sanity), Unthreaded Real-Time TFLite Single-Pair (`102.59–126.23 ms`, `7.9–9.8 FPS` on `main.py` loop), and Multi-Threaded Batched TFLite Replay (`42.75 ms`, `23.39 FPS` on NTHU 18k) — plus `4.49 MB` vs `41.46 MB` model footprint and `454.9 MB` vs `724.8 MB` peak RAM.
3. **Report Cluster-Aware Uncertainty:** Present **Sequence-Clustered ($K=27$) 95% CIs** (`[42.92%, 61.64%]` F1 on Config D/E) alongside per-subject metrics (`001, 002, 005, 006`) and explain lag-1 temporal autocorrelation ($r_1 = 0.719$) honestly rather than presenting only narrow frame-i.i.d. CIs.
4. **Leave Temporal Event Metrics as `N/A`:** State transparently that local NTHU-DDD `.jpg` keyframe gaps (`1–32` frames) and static UTA-RLDD frames prevent valid `FA/hr`, `Detection Delay`, and `Event Recall` reporting, noting `Config G`'s verified FPR reduction (`20.00% -> 5.10%` frame-level; `0.00%` on Subjects `001` & `006`) and marking continuous-video evaluation + dark sunglasses capture as future work.
