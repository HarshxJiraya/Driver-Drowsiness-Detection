# Final Metrics, Confusion Matrices & Plot Verification (`evaluation/final_audit/final_metrics_verification.md`)

**Objective:** Cross-reconcile every metric across CSV tables, JSON dumps, confusion matrices (`final_confusion_matrices/`), and publication plots (`final_publication_plots/`) under the separated Track 1 / Track 1-Proxy / Track 2 / Track 3 protocol, with zero label modifications and zero hidden False Negatives.

---

## 1. Master Reconciled Table & Cross-File Parity

Master CSV: [`corrected_results_and_discussion_tables.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/corrected_results_and_discussion_tables.csv) (`28` data rows + header = `29` lines), cross-checked row-by-row (`TP + FP + TN + FN == N`) against [`final_metrics.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_metrics.json), [`prepub_forensics.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/prepub_forensics.json), [`protocol_verification_summary.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/protocol_verification_summary.json), [`temporal_probe_results.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/temporal_probe_results.json), and [`mrl_subject_independent_results.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/mrl_subject_independent_results.json).

### Summary of Verified Reconciliations
1. **Closed-Eye Metrics Classified Explicitly as Geometric Proxy Agreement (`Track 1-Proxy`):**
   - NTHU Phase 2 (`8` seqs, `n=1,464`): `248/258` = **`96.12%`** on drowsy-folder `EAR<=0.18`; `75/99` on alert blinks with `EAR<=0.18`; **`90.48%` (`323/357`)** overall agreement with `EAR<=0.18`.
   - NTHU Full 18k (`27` seqs, `n=16,756`): `3,554/4,158` = **`85.47%`** on drowsy-folder `EAR<=0.18`; `1,308/1,749` (`74.79%`) on alert blinks; **`82.31%` (`4,862/5,907`)** overall agreement with `EAR<=0.18`.
   - `UTA-RLDD/test` (`n=907` faces): `97/119` = **`81.51%`** on `fatigue`-folder `EAR<=0.18` (`0` active frames with `EAR<=0.18`).
   - `UTA-RLDD/val` (`n=1,823` faces): `199/263` = **`75.67%`** on `fatigue`-folder `EAR<=0.18` (`+1/1` active `image_7830.jpg`, **`75.76%`** overall).
2. **All Three CPU Execution Modes Separated Strictly (No Cross-Mode Conflation):**
   - **Native Keras Single-Pair (`before_after_sanity`, NTHU `477` scored):** A=`744.41 ms (1.34 FPS)`, B=`197.08 ms (5.07 FPS)`, D=`431.87 ms (2.32 FPS)`, F=`245.47 ms (4.07 FPS)`, Peak RAM `720.8 MB`.
   - **Unthreaded Single-Pair TFLite-XNNPACK:** NTHU Sanity G=`102.59 ms (9.75 FPS)`, Peak RAM `452.7 MB`; UTA-test A=`156.54 ms (6.39 FPS)` $\rightarrow$ D=`99.80 ms (10.02 FPS)` $\rightarrow$ G=`103.74 ms (9.64 FPS)`, Peak RAM `454.9 MB` vs. `724.8 MB` Keras (also fixes `uta_mrl_full` metadata bug where `--force-tflite` showed `Keras`).
   - **16-Thread Batched TFLite Replay (`full_nthu_18k`):** `EAR_ONLY`=`13.88 ms (72.04 FPS)`, A=`60.18 ms (16.62 FPS)`, B=`48.55 ms (20.60 FPS)`, C=`43.41 ms (23.04 FPS)`, D/E/F/G=`42.75 ms (23.39 FPS)`.
3. **All Confusion Matrices Reconciled in `final_confusion_matrices/`:**
   - [`confusion_matrices.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_confusion_matrices/confusion_matrices.json) and [`confusion_matrices.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_confusion_matrices/confusion_matrices.csv) store exact verified counts for all 8 matrices:
     - `CM1` MRL `data/test` (`16,970` TFLite): `TN=8521, FP=59, FN=101, TP=8289` (`Prec 99.29%, Rec 98.80%, FPR 0.69%`)
     - `CM2` MRL Unseen `s0032–s0037` (`1,586`): `TN=831, FP=69, FN=53, TP=633` (`Prec 90.17%, Rec 92.27%, FPR 7.67%`)
     - `CM3` `UTA-RLDD/val` Early-Exit (`1,824`): `TN=911, FP=1, FN=685, TP=227` (`Prec 99.56%, Rec 24.89%, FPR 0.11%`)
     - `CM4` `UTA-RLDD/val` Always-On (`1,824`): `TN=909, FP=3, FN=685, TP=227` (`Prec 98.70%, Rec 24.89%, FPR 0.33%`)
     - `CM5` `UTA-RLDD/test` Config G (`909`): `TN=456, FP=0, FN=340, TP=113` (`Prec 100.0%, Rec 24.94%, FPR 0.00%`)
     - `CM6` NTHU 18k Config D/E (`16,756`): `TN=6212, FP=1553, FN=5179, TP=3812` (`Prec 71.05%, Rec 42.40%, FPR 20.00%`)
     - `CM7` NTHU 18k Config G Sparse `.jpg` (`16,756`): `TN=7369, FP=396, FN=8168, TP=823` (`Prec 67.51%, Rec 9.15%, FPR 5.10%`)
     - `CM8` NTHU 18k `EAR<=0.18` Proxy Only (`5,907`): `TN=441, FP=1308, FN=604, TP=3554` (`Rec 85.47%` on drowsy proxy, `74.79%` blinks flagged)
4. **All Publication Plots Synchronized under `final_publication_plots/`:**
   - [`fig1_protocol_separated_recall.png`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_publication_plots/fig1_protocol_separated_recall.png)
   - [`fig2_nthu_18k_ablation_cluster_ci.png`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_publication_plots/fig2_nthu_18k_ablation_cluster_ci.png)
   - [`fig3_validation_early_exit_and_fn_causes.png`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_publication_plots/fig3_validation_early_exit_and_fn_causes.png)
   - [`fig4_reconciled_cpu_latency_modes.png`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_publication_plots/fig4_reconciled_cpu_latency_modes.png)
   - [`fig5_final_confusion_matrices.png`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_publication_plots/fig5_final_confusion_matrices.png)
   - [`fig6_subject_variance_and_cluster_ci.png`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/final_publication_plots/fig6_subject_variance_and_cluster_ci.png)
