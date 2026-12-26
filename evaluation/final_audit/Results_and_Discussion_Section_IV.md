# IV. RESULTS AND DISCUSSION

*(Companion Section IV drafted to integrate seamlessly with Section III in `output/Methodology_Review_and_Rewrite.pdf` without repeating training dataset construction, network equations, or algorithmic formulations.)*

## Evaluation Benchmarks, Hardware Environment, and Protocol Separation

While training and validation dataset partitions ($50{,}937$ training and $16{,}980$ validation single-eye NIR crops from MRL Eye) and two-phase EfficientNet-B0 optimization settings are detailed in Section III.B–E, end-to-end evaluation was conducted across five isolated test benchmarks summarized in Table IV. All inference timings and pipeline ablations were executed in CPU-only mode (`CUDA_VISIBLE_DEVICES = -1`) on an Intel Core Ultra 7 155H workstation ($16$ physical / $22$ logical cores, $15.46\text{ GB}$ RAM, Windows OS, Python $3.11.15$, TensorFlow $2.20.0$, MediaPipe $1.0.1$, OpenCV $5.0.0$). To preserve scientific validity, evaluation is strictly separated into: (i) **Track 1** eye-state classification against human-annotated ocular labels, (ii) **Track 2** frame-level pipeline evaluation against external clip/video behavioral labels (plus explicitly labeled `EAR <= 0.18` geometric proxy slices), and (iii) **Track 3** temporal logic verification on unbroken synthetic streams versus sparse `.jpg` keyframe sequences.

### TABLE IV: EVALUATION BENCHMARKS AND SCIENTIFIC SCOPE
| Benchmark / Split | Format & Samples | Annotations & Subject Independence | Valid Evaluation Scope |
|---|---|---|---|
| **MRL Eye `data/test`** | $16{,}970$ `.png` eye crops ($8{,}580$ `awake`, $8{,}390$ `sleepy`; $4{,}816$ clear glasses, $12{,}154$ noglasses) | Human-labeled eye state; all $37$ drivers shared across train/val/test | Track 1: Within-subject eye CNN accuracy & FP32/TFLite parity |
| **MRL Unseen (`s0032–s0037`)** | $1{,}586$ `.png` eye crops from $6$ held-out drivers (disjoint model trained on `s0001–s0025`, $6{,}227$ crops) | Human-labeled eye state; $0$ subject overlap | Track 1: Cross-subject generalization without identity leakage |
| **NTHU-DDD (`data/NTHU-DDD`)** | $18{,}000$ `.jpg` keyframes ($640\times 480$, $27$ sequences, $4$ drivers: `001, 002, 005, 006`; $10{,}026$ clear glasses); $16{,}756$ post-5s scored | Clip-level `drowsy`/`notdrowsy`; $1\text{–}32$ frame gaps (median $3 = 100\text{ ms}$, max $1.067\text{ s}$ at $30\text{ FPS}$) | Track 2 (Configs `EAR_ONLY`, `A–E`), head pose, clear-glasses FPR (`N/A` real temporal delay/FA/hr) |
| **UTA-RLDD (`val` & `test`)** | `val`: $1{,}824$ ($912$ `active` / $912$ `fatigue`); `test`: $909$ ($456$ / $453$, $907$ faces), static $896\times 592$ `.jpg` | Binary video-level `active` vs. `fatigue`; filename prefixes overlap across splits | Track 2: Static validation Early-Exit check (`val`) & untouched static test (`test`) |
| **Synthetic Temporal Probe** | $5$ unbroken $30\text{ FPS}$ state sequences ($4.0\text{–}15.0\text{ s}$) | Exact millisecond onset/offset cues (blinks, glitches, occluded yawns/nods) | Track 3-Unit: Deterministic verification of `DrowsinessDetector` timers |

---

## 4.A Training and Validation Performance

Consistent with the two-phase transfer learning schedule in Section III.E, Table V reports exact training and validation convergence across both optimization phases recorded in `notebooks/eye_model_training.ipynb` ($1{,}592$ steps/epoch, batch size $32$). During **Phase 1** (frozen backbone, $\eta_1 = 1.0\times 10^{-3}$ decayed via `ReduceLROnPlateau` to $2.0\times 10^{-4}$ at Epoch 11), training accuracy rose from $94.69\%$ (loss $0.1411$) at Epoch 1 to $97.64\%$ (loss $0.0643$) at Epoch 15, while validation accuracy improved from $96.93\%$ ($0.0805$) to a Phase 1 peak of $98.06\%$ ($0.0510$) at Epoch 13 ($98.02\%$ / $0.0516$ at Epoch 15).

Restoring the Epoch 13 Phase 1 checkpoint and initiating **Phase 2** selective fine-tuning (top $30\%$ of EfficientNet-B0 unfrozen with frozen `BatchNormalization` layers, $\eta_2 = 1.0\times 10^{-4}$) yielded immediate representation gains: training accuracy increased from $97.73\%$ (loss $0.0669$) in Phase 2 Epoch 1 to $99.12\%$ (loss $0.0238$) in Epoch 8 (decayed to $2.0\times 10^{-5}$), while validation loss reached its global minimum of **$0.0302$** with **$99.00\%$ validation accuracy** at **Epoch 5**. `EarlyStopping` (`patience = 4` on `val_loss`) halted training during Epoch 9 and restored the Epoch 5 weights (`MRL_fineTuned.keras`), verified directly on the full validation split ($531$ batches: $99.00\%$ accuracy, $0.0302$ loss).

### TABLE V: TWO-PHASE TRAINING AND VALIDATION CONVERGENCE ON MRL EYE
| Phase & Epoch | Learning Rate | Train Loss | Train Acc. | Val. Loss | Val. Acc. |
|---|---:|---:|---:|---:|---:|
| Phase 1 — Epoch 1 | $1.0\times 10^{-3}$ | $0.1411$ | $94.69\%$ | $0.0805$ | $96.93\%$ |
| Phase 1 — Epoch 5 | $1.0\times 10^{-3}$ | $0.0906$ | $96.64\%$ | $0.0624$ | $97.43\%$ |
| Phase 1 — Epoch 10 | $1.0\times 10^{-3}$ | $0.0805$ | $97.00\%$ | $0.0573$ | $97.84\%$ |
| Phase 1 — Epoch 13 *(best P1)* | $2.0\times 10^{-4}$ | $0.0667$ | $97.57\%$ | $0.0510$ | $98.06\%$ |
| Phase 1 — Epoch 15 | $2.0\times 10^{-4}$ | $0.0643$ | $97.64\%$ | $0.0516$ | $98.02\%$ |
| Phase 2 — Epoch 1 | $1.0\times 10^{-4}$ | $0.0669$ | $97.73\%$ | $0.0420$ | $98.35\%$ |
| Phase 2 — Epoch 3 | $1.0\times 10^{-4}$ | $0.0408$ | $98.60\%$ | $0.0324$ | $98.92\%$ |
| **Phase 2 — Epoch 5 *(restored best)*** | $1.0\times 10^{-4}$ | $0.0339$ | $98.80\%$ | **$0.0302$** | **$99.00\%$** |
| Phase 2 — Epoch 8 | $2.0\times 10^{-5}$ | $0.0238$ | $99.12\%$ | $0.0315$ | $99.01\%$ |

---

## 4.B Held-Out Test-Set Evaluation on MRL

### Class-Mapping Reconciliation and Within-Subject Test Results
As flagged in Section III.B, alphabetical directory loading assigns index `0 -> awake` ($8{,}580$ test crops) and index `1 -> sleepy` ($8{,}390$ test crops). Reconciling that swapped class label in the notebook test evaluation (`notebooks/evaluation.ipynb`, $531$ batches of size $32$), `MRL_fineTuned.keras` achieved **$99.06\%$ test accuracy**, **$0.0245$ test loss**, and **$0.94\%$ error rate** ($16{,}810$ correct, $160$ errors): `TN = 8,507` (`awake -> awake`), `FP = 73` (`awake -> sleepy`), `FN = 87` (`sleepy -> awake`), and `TP = 8,303` (`sleepy -> sleepy`), corresponding to `Sleepy` Precision $= 99.13\%$, Recall $= 98.96\%$, F1-score $= 99.05\%$ (and `Awake` Precision $= 98.99\%$, Recall $= 99.15\%$).

Evaluating via OpenCV bilinear `BGR2RGB` preprocessing in the standalone runtime harness yields virtually identical Keras parity (**`99.07%` accuracy**, `8,303 TP / 71 FP / 8,509 TN / 87 FN`, `99.15%` precision, `98.96%` recall, `99.06%` F1) and confirms negligible quantization/conversion drift in **TFLite-XNNPACK**: **`99.06%` accuracy**, `8,289 TP / 59 FP / 8,521 TN / 101 FN` (**$99.29\%$ precision, $98.80\%$ recall, $99.04\%$ F1, $0.69\%$ FPR**). Across eyewear strata under NIR illumination, TFLite achieves **$98.90\%$ accuracy** with clear glasses ($n=4{,}816$) versus **$99.12\%$** without glasses ($n=12{,}154$).

### Cross-Subject Generalization Audit (`s0032–s0037`)
Because all $37$ MRL subjects appear in both training and test directories, we trained an identity-disjoint model with an identical frozen EfficientNet-B0 + Dense head strictly on `s0001–s0025` ($6{,}227$ crops), validated on `s0026–s0031` ($1{,}605$ crops), and evaluated on the $6$ completely unseen drivers `s0032–s0037` ($1{,}586$ crops). On strictly unseen drivers, performance remained strong at **$92.31\%$ accuracy, $90.17\%$ precision, $92.27\%$ recall, $91.21\%$ F1, and $7.67\%$ FPR** ($633$ TP, $69$ FP, $831$ TN, $53$ FN; per-subject F1 ranging from $75.68\%$ on `s0035` to $95.89\%$ on `s0034`). The $-6.75\text{ pp}$ gap relative to within-subject testing quantifies the true effect of subject-specific ocular morphology when identity leakage is removed.

---

## 4.C External Dataset Evaluation (`NTHU-DDD` and `UTA-RLDD`)

### Ground-Truth Granularity and EAR-Proxy Classification
Direct disk inspection confirms that `NTHU-DDD` and `UTA-RLDD` contain sequence/video-level behavioral folder labels (`drowsy`/`notdrowsy`, `active`/`fatigue`) and **no independent human frame-level eye-state ground truth**. Therefore:
- Filtering drowsy-folder frames to `EAR <= 0.18` measures **agreement with an `EAR <= 0.18` geometric proxy**, not independently validated closed-eye accuracy. Under this proxy, Config `D/E` achieves **`85.47%` agreement** ($3{,}554 / 4{,}158$) across all $27$ NTHU sequences (and `96.12%`, $248/258$, on the Phase 2 8-sequence stride-4 diagnostic), while on `notdrowsy` frames containing natural blinks (`EAR <= 0.18`, $n=1{,}749$), the CNN predicts `Sleepy` on `1,308` (`74.79%`), yielding **`82.31%` ($4{,}862 / 5{,}907$) overall agreement with `EAR <= 0.18`**. Similarly, `UTA-RLDD/test` reaches **`81.51%` ($97/119$)** and `UTA-RLDD/val` reaches **`75.67%` ($199/263$)** `EAR <= 0.18` proxy agreement.
- Against **unadjusted behavioral folder labels across all EAR regimes (Track 2)**, Config `D/E` achieves **`71.05%` precision, `42.40%` recall, `53.11%` F1, and `20.00%` FPR** (`3,812 TP / 1,553 FP / 6,212 TN / 5,179 FN`) on Full NTHU-DDD ($16{,}756$ post-5s frames; Seq-Cluster $K=27$ 95% CI F1: `[42.92%, 61.64%]`), and **`100.0%` precision, `24.94%` recall, `39.93%` F1, `0.00%` FPR** (`113 TP / 0 FP / 456 TN / 340 FN`) on untouched `UTA-RLDD/test` ($n=909$ total, $907$ detected faces).

### Controlled Before/After Engineering Gains (Identical Weights)
Upgrading periocular cropping from fixed $15\text{-px}$ rectangular boxes + strict `AND` gating to proportional $1.8\times$ square crops + soft bilateral fusion (`avg >= 0.50 & min >= 0.25`) on **identical `MRL_fineTuned` weights** increased `EAR<=0.18` proxy recall from $34.88\% \to 96.12\%$ ($+61.24\text{ pp}$) on NTHU Phase 2 and $29.41\% \to 81.51\%$ ($+52.10\text{ pp}$) on `UTA-RLDD/test`, eliminated the $0.00\%$ blind spot on NTHU Subject `006` ($0.00\% \to 27.35\%$ full D/E recall), and raised overall `UTA-RLDD/test` recall from $10.64\%$ to $24.94\%$ at $100.0\%$ precision. Facial-skin luminance normalization (`eye/skin < 0.42`) simultaneously eliminated dim-lighting false occlusion triggers from $14.99\%$ ($136/907$) to **`0.00%`** on `UTA-RLDD/test` and **`0.00%`** across all $10{,}026$ clear prescription-glasses NTHU frames, while maintaining `60/60 (100%)` synthetic dark-sunglasses detection.

---

## 4.D Prediction Confidence and Error Analysis

### Softmax Confidence Separation on MRL
Across the $16{,}970$ MRL test images (`notebooks/evaluation.ipynb`), mean prediction confidence was **$98.93\%$** (range $50.23\%\text{–}100.00\%$). Correctly classified crops averaged **$99.19\%$ confidence** versus **$70.96\%$** on the $160$ misclassified crops (**$28.23\text{ pp}$ margin**). The $12$ lowest-confidence samples ($50.23\%\text{–}51.18\%$) occurred in near-symmetric borderline eyelid states ($5$ `awake`, $7$ `sleepy` near $0.50$).

### Stage-by-Stage False-Negative Funnel on Behavioral Videos
Because sequence/video-level labels mark an entire fatigued driving episode as positive even while drivers blink, yawn, or look forward with open eyes, a frame-level eye classifier **correctly outputs `Awake`** on open-eyed frames inside `drowsy`/`fatigue` folders. Tracing all $5{,}179$ Config `D/E` FNs on Full NTHU 18k and $340$ FNs on `UTA-RLDD/test` without relabeling proves:
1. **Open/Semi-Open Eyes Dominate Behavioral FNs:** **$88.61\%$ ($4{,}589 / 5{,}179$)** of NTHU D/E FNs (`2,376` early-exit skipped where CNN agrees `Awake` + `2,213` invoked CNN confident `Awake < 0.30`) and **$91.47\%$ ($311 / 340$)** of `UTA-RLDD/test` FNs occur on frames where eyes appear open or transitional (`EAR > 0.18`). Config `D/E` recall on NTHU drops sharply by EAR band: $85.47\%$ (`EAR <= 0.18`) $\to 6.05\%$ ($0.18 < \text{EAR} \le 0.28$) $\to 3.74\%$ (`EAR > 0.28`, yawn-only).
2. **Negligible Early-Exit & Occlusion Loss:** Only `119` ($2.30\%$) of NTHU FNs and `0` (`EAR <= 0.28`) on UTA were skipped by early-exit when CNN would have fired, with $0$ false-occlusion FNs and only $11$ ($0.21\%$) NTHU / $2$ ($0.59\%$) UTA missed faces.

### Per-Subject Heterogeneity and Cluster Dependence
Sequential frames in NTHU-DDD exhibit strong lag-1 correctness autocorrelation ($r_1 = 0.719$), invalidating naive i.i.d. frame bootstrap CIs (`F1 [52.12%, 54.11%]`). Sequence-cluster resampling ($K=27$, $B=2{,}000$) widens 95% CIs roughly $9\times$: Config `D/E` Prec `[50.57%, 91.00%]`, Rec `[35.02%, 50.17%]`, F1 **`[42.92%, 61.64%]`**, and FPR `[7.65%, 33.77%]` (`K=4` subject-cluster F1: `[42.90%, 59.53%]`). Across the $4$ NTHU subjects, Subject `005` ($n=5{,}559$, naturally narrow eyes `EAR med = 0.254`, $-35.1^\circ$ yaw, $+11.4^\circ$ upward pitch) accounts for **$69.9\%$ ($1{,}085 / 1{,}553$)** of all Config `D/E` FPs and **$90.9\%$ ($360 / 396$)** of Config `G` FPs (FPR $47.69\%$ D/E, $15.82\%$ G), whereas Subjects `001` ($n=4{,}883$) and `006` ($n=1{,}699$, both wearing clear glasses) achieve **$0.00\%$ FPR** under Config `G` ($5.46\%$ and $6.45\%$ under D/E).

---

## 4.E Model Footprint and Computational Profiling

Converting `MRL_fineTuned.keras` (**$43{,}468{,}989$ bytes** / $43.47\text{ MB}$ / $41.46\text{ MiB}$) to `MRL_fineTuned.tflite` (**$4{,}707{,}192$ bytes** / $4.71\text{ MB}$ / $4.49\text{ MiB}$) achieves an **$89.17\%$ storage reduction** (accompanied by `face_landmarker.task` at $3{,}758{,}596\text{ bytes}$). Isolated subprocess process RSS/Peak Working Set drops **$37.2\%$**, from **$724.8\text{ MB}$ (Keras)** to **$454.9\text{ MB}$ (TFLite)** on `UTA-test` ($720.8 \to 452.7\text{ MB}$ on NTHU sanity).

To avoid conflating distinct workloads, Table VI separates all three measured CPU runtime regimes:
1. **Single-Eye Micro-Benchmark (`MRL data/test`):** TFLite-XNNPACK reduces mean latency $1.87\times$ ($388.85 \to 207.61\text{ ms}$) and tightens P95 tail latency $2.95\times$ ($656.27 \to 222.11\text{ ms}$).
2. **Real-Time Unthreaded Single-Stream Pipeline (`before_after_sanity` NTHU & `UTA-test`):** On NTHU sanity (`477` scored), Always-On Keras `A` runs at $744.41\text{ ms}$ ($1.34\text{ FPS}$). Geometry-guided Early-Exit (`B`, $80.18\%$ skip) cuts latency $3.78\times$ to $197.08\text{ ms}$ ($5.07\text{ FPS}$); upgrading full-pipeline Config `F` (Keras, $245.47\text{ ms}$, $4.07\text{ FPS}$) to **TFLite-XNNPACK Config `G`** yields **$102.59\text{ ms/frame}$ ($9.75\text{ FPS}$, P95 $198.70\text{ ms}$)** — a **$7.26\times$ end-to-end speedup** over `A`. On `UTA-RLDD/test` (`n=909`), `--force-tflite` unthreaded execution progresses from $156.54\text{ ms}$ ($6.39\text{ FPS}$, `A`) to $99.80\text{ ms}$ ($10.02\text{ FPS}$, `D`) and $103.74\text{ ms}$ ($9.64\text{ FPS}$, `G`).
3. **16-Thread Batched TFLite Replay (`full_nthu_18k`):** Amortizing batched `XNNPACK` CNN calls alongside sequential MediaPipe `VIDEO` tracking reduces end-to-end latency from $60.18\text{ ms}$ ($16.62\text{ FPS}$, `A`) to **$42.75\text{ ms}$ ($23.39\text{ FPS}$, `D–G`)** via $38.30\%$ CNN skipping (`EAR_ONLY`: $13.88\text{ ms}$ / $72.04\text{ FPS}$).

### TABLE VI: NON-CONFLATED CPU COMPUTATIONAL PROFILING ACROSS EXECUTION MODES
| Benchmark Scope & Runtime Mode | Config / Backend | CNN % | Avg (ms) | P95 (ms) | FPS | Peak RAM (MB) |
|---|---|---:|---:|---:|---:|---:|
| MRL Single-Eye Crop (`16,970`) | Keras / TFLite-XNNPACK | $100.0\%$ | $388.85$ / $207.61$ | $656.27$ / $222.11$ | $2.57$ / $4.82$ | — |
| NTHU Sanity Single-Stream (`477`) | `A` (Keras) $\to$ `F` (Keras) $\to$ **`G` (TFLite)** | $100\% \to 51.7\% \to 51.7\%$ | $744.41 \to 245.47 \to \mathbf{102.59}$ | $866.78 \to 489.59 \to \mathbf{198.70}$ | $1.34 \to 4.07 \to \mathbf{9.75}$ | $720.8 \to \mathbf{452.7}$ |
| UTA-RLDD/test Single-Pair (`909`) | `A` $\to$ `D` $\to$ **`G` (TFLite)** | $100\% \to 67.6\% \to 67.6\%$ | $156.54 \to 99.80 \to \mathbf{103.74}$ | $169.70 \to 149.59 \to \mathbf{153.72}$ | $6.39 \to 10.02 \to \mathbf{9.64}$ | $724.8 \to \mathbf{454.9}$ |
| Full NTHU 18k 16-Thd Replay (`16,756`) | `EAR_ONLY` / `A` $\to$ `B` $\to$ **`D–G` (TFLite)** | $0\%$ / $100\% \to 74.2\% \to \mathbf{61.7\%}$ | $13.88$ / $60.18 \to 48.55 \to \mathbf{42.75}$ | $19.33$ / $72.27 \to 70.54 \to \mathbf{69.82}$ | $72.04$ / $16.62 \to 20.60 \to \mathbf{23.39}$ | — |

---

## 4.F Complete System Evaluation and Ablation Study

Evaluating identical post-5s NTHU-DDD frames ($n=16{,}756$) and identical static `UTA-RLDD/val` (`n=1,824`) / `UTA-RLDD/test` (`n=909`) images isolates each contribution across Configs `EAR_ONLY` and `A–G` (Table VII):
- **Geometry-Only (`EAR_ONLY`) vs. Always-On CNN (`A`):** Static `EAR <= 0.28` alone triggers high recall ($83.97\%$) but suffers an untenable **$62.92\%$ FPR** ($4{,}886$ FPs). Replacing raw EAR thresholding with `A` cuts FPs by $64.0\%$ ($4{,}886 \to 1{,}760$, FPR $22.67\%$) and lifts precision $60.71\% \to 68.86\%$, at the cost of $100.0\%$ CNN invocation.
- **Early-Exit Screening (`B` vs. `A`):** Skipping CNN inference for `EAR > 0.28` cuts compute **$25.79\text{ pp}$** ($100.0\% \to 74.21\%$), lowers FPR ($22.67\% \to 21.91\%$), and eliminates $59$ false eye-CNN positives while losing only $1$ TP (McNemar $b=1, c=59, p = 1.06\times 10^{-16}$). **Validation Split Proof (`UTA-RLDD/val`, $n=1{,}824$, disjoint from test):** Early-Exit (`66.34%` CNN invoked) matches Always-On (`99.95%` invoked) on **exact `227` TPs**, cuts False Positives **$3$-fold (`3 -> 1`, `0.33% -> 0.11%` FPR)** by blocking open-eyed false triggers (`image_1080_(7).jpg` EAR $0.2805$, `image_900_(5).jpg` EAR $0.2800+$), and confirms threshold stability without tuning on test data.
- **Calibration & Pitch Compensation (`B -> C -> D`):** Adding 5s Median/MAD calibration (`C`) and `solvePnP` pitch scaling (`D`) raises CNN skip rate to **$38.30\%$** ($61.70\%$ invoked), trims FPR further to **$20.00\%$**, and raises precision to **$71.05\%$** (F1 $53.11\%$).
- **Occlusion Gate (`E`) & Temporal Persistence (`F -> G`):** Clear-glasses specificity stays at **$0.00\%$ false occlusion** across NTHU (`10,026` glasses frames) and UTA (`2,733` combined val/test images). Enabling `DrowsinessDetector` (`F/G`) suppresses transient blink bursts and drops NTHU frame FPR from **`20.00%` to `5.10%`** (`0.00%` on Subjects `001` & `006`) while lowering sparse `.jpg` frame recall to `9.15%` because $14.87\%$ of keyframe gaps ($1\text{–}32$ frames) exceed the $0.20\text{ s}$ grace window (accounting for `2,295` eye-timer, `610` confirmation, and `182` yawn-timer FNs beyond `5,070` frame-level `D` and `11` no-face misses totaling `8,168`); consequently, continuous temporal metrics (`FA/hr`, `Detection Delay`, `Event Recall`) are reported strictly as **`N/A`**.
- **Deterministic Continuous Temporal Unit Verification:** Separately from sparse `.jpg` files, synthetic unbroken $30\text{ FPS}$ probes (`test/drowsiness_logic_test.py`, `evaluation/temporal_probe.py`; $6/6$ test suites pass) confirm exact specification compliance: `$3.567\text{ s}$` eye-closure alert (`2.0 s` + `1.5 s` confirmation), **$0$ false alerts** across $15\text{ s}$ of $0.25\text{ s}$ normal blinks, immunity to $\le 0.20\text{ s}$ single-frame glitches, and occluded fallback alerts (`4.567 s` yawn; `2.567 s` compound nod-yawn).

### TABLE VII: FULL-SCALE ABLATION SUMMARY (`NTHU-DDD` 16,756 FRAMES & `UTA-RLDD/test` 909 FRAMES)
| Dataset & Config | CNN % | Prec % | Rec % | F1 % | FPR % | Cluster / Frame 95% F1 CI | Temporal Event Metrics |
|---|---:|---:|---:|---:|---:|---|---|
| **NTHU — `EAR_ONLY`** | $0.00\%$ | $60.71\%$ | $83.97\%$ | $70.47\%$ | $62.92\%$ | `[69.81%, 71.15%]` *(i.i.d.)* | `N/A` (.jpg gaps) |
| **NTHU — `A` (Always-On)** | $100.0\%$ | $68.86\%$ | $43.28\%$ | $53.15\%$ | $22.67\%$ | `[41.99%, 62.45%]` *(K=27)* | `N/A` (.jpg gaps) |
| **NTHU — `B` (Early-Exit)** | $74.21\%$ | $69.58\%$ | $43.27\%$ | $53.35\%$ | $21.91\%$ | `[42.49%, 62.38%]` *(K=27)* | `N/A` (.jpg gaps) |
| **NTHU — `C` (+ Calibration)** | $63.13\%$ | $70.95\%$ | $42.40\%$ | $53.08\%$ | $20.10\%$ | `[52.08%, 54.08%]` *(i.i.d.)* | `N/A` (.jpg gaps) |
| **NTHU — `D/E` (+ Pose/Occ)** | **$61.70\%$** | **$71.05\%$** | $42.40\%$ | $53.11\%$ | $20.00\%$ | **`[42.92%, 61.64%]`** *(K=27)* | `N/A` (.jpg gaps) |
| **NTHU — `F/G` (+ Temporal)** | $61.70\%$ | $67.51\%$ | $9.15\%$ | $16.12\%$ | **$5.10\%$** | `[10.71%, 21.01%]` *(K=27)* | `N/A` (.jpg gaps) |
| **UTA-test — `A` (Always-On)** | $100.0\%$ | $100.0\%$ | $24.94\%$ | $39.93\%$ | $0.00\%$ | `[34.67%, 44.90%]` *(frame)* | `N/A` (static imgs) |
| **UTA-test — `B–G` (Cascaded)** | **$67.59\%$** | **$100.0\%$** | $24.94\%$ | $39.93\%$ | **$0.00\%$** | `[34.67%, 44.90%]` *(frame)* | `N/A` (static imgs) |

---

## 4.G Discussion and Limitations

Taken together, the separated Track 1–3 evidence validates the central architectural premise of Section III: combining `O(1)` geometric screening, proportional square periocular cropping with soft bilateral CNN fusion, personalized Median/MAD pose-compensated calibration, and XNNPACK-accelerated TFLite deployment cuts deep-network invocations by **$32.4\%\text{–}38.3\%$** on real faces, improves end-to-end single-stream CPU speed up to **$7.26\times$** (and $23.39\text{ FPS}$ under multi-threaded replay), and suppresses Always-On false positives without sacrificing true closed-eye detections.

Nevertheless, five empirical boundaries constrain interpretation and define future work:
1. **Absence of Unbroken Driving Video Streams:** Extracted `.jpg` keyframe gaps on NTHU-DDD ($1\text{–}32$ frames) and static `UTA-RLDD` frames preclude empirical measurement of real-world `False Alarms/hour`, `Detection Delay`, and `Event Recall`; evaluating full continuous `.mp4/.avi` driving sessions (`YawDD`, raw `NTHU-DDD`/`UTA-RLDD` videos) remains essential next-phase work.
2. **Coarse Behavioral Labels vs. Ocular Ground Truth:** Frame-level recall ceilings ($42.40\%$ NTHU, $24.94\%$ UTA) reflect clip-level open-eye frames rather than CNN blindness (`85.47%` / `81.51%` `EAR <= 0.18` proxy agreement).
3. **Dark Sunglasses Ground Truth Gap:** While clear prescription eyewear yields $0.00\%$ false occlusion triggers and synthetic dark lenses pass $100\%$ unit checks, empirical occlusion recall under genuine dark sunglasses requires dedicated on-road capture.
4. **Subject Count and Identity Generalization:** NTHU-DDD spans only $K=4$ subjects (creating wide cross-subject variance driven largely by narrow-aperture Subject `005`), and MRL `99.06%` accuracy drops to $92.31\%$ on strictly unseen subjects; future multi-site validation should target $N \ge 15\text{–}30$ diverse drivers.
5. **CPU Throughput Headroom:** Real-time unthreaded TFLite runs at $9.64\text{–}10.02\text{ FPS}$ on laptop CPU (`100–104 ms/frame`), indicating that $>25\text{–}30\text{ FPS}$ sustained in-cabin deployment benefits from multi-threaded pipelining (`VideoStream`) or dedicated NPU/GPU delegates.
