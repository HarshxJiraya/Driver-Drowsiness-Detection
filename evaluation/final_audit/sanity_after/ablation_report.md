# Driver Drowsiness Detection — Audited Ablation & Dataset Validation Report

> [!WARNING]
> **PRELIMINARY SANITY EVALUATION ONLY:** Subset limits (`--max-videos` / `--max-seconds` / sample cap) were active. Do not cite these subset counts as final paper numbers.

## 1. Hardware, Runtime & Label Verification
- **OS:** Windows-10-10.0.26300-SP0
- **CPU:** Intel(R) Core(TM) Ultra 7 155H (16 physical / 22 logical cores)
- **RAM:** 15.46 GB | Isolated Process Peak Working Set -> Keras: `721.8 MB`, TFLite: `454.1 MB`
- **Software Stack:** Python 3.11.15, TensorFlow 2.20.0, OpenCV 5.0.0, MediaPipe 1.0.1, NumPy 2.4.6
- **CPU Enforcement:** `CUDA_VISIBLE_DEVICES=-1`
- **MRL Label Mapping Check:** `verified=True` (`Awake=10/10`, `Sleepy=10/10`)
- **Latency Timing Boundary:** `time.perf_counter()` wraps MediaPipe detection -> geometric extraction -> pose/occlusion -> CNN (if invoked) -> decision logic per frame, excluding disk I/O (`cv2.imread`/`cap.read`), HUD rendering, and a 1-frame MediaPipe warmup.
- **Warmup Leakage Guard:** For temporal/sequence clips > 5s, the `[0.0s, 5.0s]` unsupervised calibration window is excluded from test scoring across **all configs A–G** so every configuration is scored on identically indexed post-warmup samples.

## 2. Configuration-Wise Ablation Results (Configs A - G)

| Dataset (Level) | Config | Backend | Scored / Total | CNN (%) | Skip (%) | Avg (ms) | P95 (ms) | FPS | Prec (%) | Rec (%) | F1 (%) | FPR (%) | TP/FP/TN/FN | FA/hr | Delay (s) | EvRec (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| NTHU-DDD (Sequence Frame-Level) | A | Keras | 80/166 | 100.0 | 0.0 | 797.58 | 866.67 | 1.25 | 0.0 | 0.0 | 0.0 | 8.75 | 0/7/73/0 | N/A | N/A | N/A |
| NTHU-DDD (Sequence Frame-Level) | B | Keras | 80/166 | 13.86 | 86.14 | 138.82 | 837.13 | 7.2 | 0.0 | 0.0 | 0.0 | 8.75 | 0/7/73/0 | N/A | N/A | N/A |
| NTHU-DDD (Sequence Frame-Level) | C | Keras | 80/166 | 19.88 | 80.12 | 184.05 | 839.77 | 5.43 | 0.0 | 0.0 | 0.0 | 8.75 | 0/7/73/0 | N/A | N/A | N/A |
| NTHU-DDD (Sequence Frame-Level) | D | Keras | 80/166 | 19.88 | 80.12 | 184.78 | 840.68 | 5.41 | 0.0 | 0.0 | 0.0 | 8.75 | 0/7/73/0 | N/A | N/A | N/A |
| NTHU-DDD (Sequence Frame-Level) | E | Keras | 80/166 | 19.88 | 80.12 | 181.8 | 832.19 | 5.5 | 0.0 | 0.0 | 0.0 | 8.75 | 0/7/73/0 | N/A | N/A | N/A |
| NTHU-DDD (Sequence Frame-Level) | F | Keras | 80/166 | 19.88 | 80.12 | 176.85 | 819.05 | 5.65 | 0.0 | 0.0 | 0.0 | 0.0 | 0/0/80/0 | N/A | N/A | N/A |
| NTHU-DDD (Sequence Frame-Level) | G | TFLite-XNNPACK | 80/166 | 19.88 | 80.12 | 65.88 | 305.73 | 15.18 | 0.0 | 0.0 | 0.0 | 0.0 | 0/0/80/0 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | A | Keras | 100/100 | 100.0 | 0.0 | 804.81 | 862.92 | 1.24 | 100.0 | 54.0 | 70.13 | 0.0 | 27/0/50/23 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | B | Keras | 100/100 | 61.0 | 39.0 | 497.63 | 864.56 | 2.01 | 100.0 | 54.0 | 70.13 | 0.0 | 27/0/50/23 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | C | Keras | 100/100 | 61.0 | 39.0 | 487.21 | 840.5 | 2.05 | 100.0 | 54.0 | 70.13 | 0.0 | 27/0/50/23 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | D | Keras | 100/100 | 61.0 | 39.0 | 487.92 | 834.25 | 2.05 | 100.0 | 54.0 | 70.13 | 0.0 | 27/0/50/23 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | E | Keras | 100/100 | 61.0 | 39.0 | 478.58 | 857.77 | 2.09 | 100.0 | 54.0 | 70.13 | 0.0 | 27/0/50/23 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | F | Keras | 100/100 | 61.0 | 39.0 | 460.36 | 802.88 | 2.17 | 100.0 | 54.0 | 70.13 | 0.0 | 27/0/50/23 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | G | TFLite-XNNPACK | 100/100 | 61.0 | 39.0 | 187.22 | 493.92 | 5.34 | 100.0 | 50.0 | 66.67 | 0.0 | 25/0/50/25 | N/A | N/A | N/A |

### IEEE LaTeX Ablation Table

```latex
\begin{table*}[t]
\centering
\caption{Stepwise Ablation Study (Configs A--G) Evaluated Under Fixed CPU Execution}
\label{tab:ablation_ag}
\begin{tabular}{lllrrrrrrrrr}
\toprule
\textbf{Dataset} & \textbf{Cfg} & \textbf{Runtime} & \textbf{N} & \textbf{CNN (\%)} & \textbf{Skip (\%)} & \textbf{Avg (ms)} & \textbf{P95 (ms)} & \textbf{FPS} & \textbf{Prec (\%)} & \textbf{Rec (\%)} & \textbf{F1 (\%)} \\
\midrule
NTHU-DDD & A & Keras & 80 & 100.0 & 0.0 & 797.58 & 866.67 & 1.25 & 0.0 & 0.0 & 0.0 \\
NTHU-DDD & B & Keras & 80 & 13.86 & 86.14 & 138.82 & 837.13 & 7.2 & 0.0 & 0.0 & 0.0 \\
NTHU-DDD & C & Keras & 80 & 19.88 & 80.12 & 184.05 & 839.77 & 5.43 & 0.0 & 0.0 & 0.0 \\
NTHU-DDD & D & Keras & 80 & 19.88 & 80.12 & 184.78 & 840.68 & 5.41 & 0.0 & 0.0 & 0.0 \\
NTHU-DDD & E & Keras & 80 & 19.88 & 80.12 & 181.8 & 832.19 & 5.5 & 0.0 & 0.0 & 0.0 \\
NTHU-DDD & F & Keras & 80 & 19.88 & 80.12 & 176.85 & 819.05 & 5.65 & 0.0 & 0.0 & 0.0 \\
NTHU-DDD & G & TFLite-XNNPACK & 80 & 19.88 & 80.12 & 65.88 & 305.73 & 15.18 & 0.0 & 0.0 & 0.0 \\
UTA-RLDD & A & Keras & 100 & 100.0 & 0.0 & 804.81 & 862.92 & 1.24 & 100.0 & 54.0 & 70.13 \\
UTA-RLDD & B & Keras & 100 & 61.0 & 39.0 & 497.63 & 864.56 & 2.01 & 100.0 & 54.0 & 70.13 \\
UTA-RLDD & C & Keras & 100 & 61.0 & 39.0 & 487.21 & 840.5 & 2.05 & 100.0 & 54.0 & 70.13 \\
UTA-RLDD & D & Keras & 100 & 61.0 & 39.0 & 487.92 & 834.25 & 2.05 & 100.0 & 54.0 & 70.13 \\
UTA-RLDD & E & Keras & 100 & 61.0 & 39.0 & 478.58 & 857.77 & 2.09 & 100.0 & 54.0 & 70.13 \\
UTA-RLDD & F & Keras & 100 & 61.0 & 39.0 & 460.36 & 802.88 & 2.17 & 100.0 & 54.0 & 70.13 \\
UTA-RLDD & G & TFLite-XNNPACK & 100 & 61.0 & 39.0 & 187.22 & 493.92 & 5.34 & 100.0 & 50.0 & 66.67 \\
\bottomrule
\end{tabular}
\end{table*}
```

## 3. Component-Specific Validation Metrics

### 3.1 EAR Stability & Alert Geometric Trigger Rate vs. Head Pitch (NTHU-DDD `notdrowsy`)

**Config C (B + Personalized 5s Calibration)** (`calibrated=2/2`):

| Pitch Bin | Alert Frames | EAR Mean | EAR Std | Geom EAR <= Thresh (%) |
| :--- | ---: | ---: | ---: | ---: |
| pitch < -15 deg | 0 | None | None | None |
| -15 <= pitch < -5 deg | 0 | None | None | None |
| -5 <= pitch < 5 deg (neutral) | 50 | 0.3475 | 0.018 | 6.0 |
| pitch >= 5 deg | 30 | 0.2675 | 0.0785 | 60.0 |

**Config D (C + solvePnP Pitch Compensation)** (`calibrated=2/2`):

| Pitch Bin | Alert Frames | EAR Mean | EAR Std | Geom EAR <= Thresh (%) |
| :--- | ---: | ---: | ---: | ---: |
| pitch < -15 deg | 0 | None | None | None |
| -15 <= pitch < -5 deg | 0 | None | None | None |
| -5 <= pitch < 5 deg (neutral) | 50 | 0.3475 | 0.018 | 6.0 |
| pitch >= 5 deg | 30 | 0.2675 | 0.0785 | 60.0 |

### 3.2 Occlusion Fallback & Clear-Glasses Specificity

| Dataset | Config | Fallback Activation (%) | Clear-Glasses False Occlusion (%) | Occlusion Precision | Occlusion Recall |
| :--- | :--- | ---: | ---: | :--- | :--- |
| NTHU-DDD | D | 0.0 | 0.0 | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |
| NTHU-DDD | E | 0.0 | 0.0 | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |
| NTHU-DDD | F | 0.0 | 0.0 | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |
| NTHU-DDD | G | 0.0 | 0.0 | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |
| UTA-RLDD | D | 0.0 | N/A | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |
| UTA-RLDD | E | 0.0 | N/A | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |
| UTA-RLDD | F | 0.0 | N/A | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |
| UTA-RLDD | G | 0.0 | N/A | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |

### 3.3 MRL Eye Dataset Standalone CNN Benchmark (`data/test`)
> [!NOTE]
> MRL data/train, val, and test share all 37 subjects (within-subject random split).

| Runtime | Samples | Acc (%) | Prec (%) | Rec (%) | F1 (%) | FPR (%) | Avg Eye Latency (ms) | Clear Glasses Acc (%) | No-Glasses Acc (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TFLite-XNNPACK | 600 | 98.33 | 98.33 | 98.33 | 98.33 | 1.67 | 183.61 | 98.37 (n=245) | 98.31 (n=355) |
| Keras | 600 | 98.0 | 97.68 | 98.33 | 98.01 | 2.33 | 614.48 | 97.55 (n=245) | 98.31 (n=355) |

# Dataset Availability & Scientific Suitability Report

| Dataset | Available | Format | Images / Videos | Subjects | Labels | Continuous Temporal? | Dark Sunglasses? | Suitable Evaluations |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| MRL Eye Dataset | Yes | Extracted single-eye NIR cropped images (.png) | 84887 imgs | 37 (shared train/val/test) | Awake (0), Sleepy (1) | **No** | **No** (NIR clear glasses only) | Eye CNN binary accuracy, Keras vs TFLite eye parity |
| NTHU-DDD | Yes | Subsampled extracted JPG keyframes only (NO raw videos) | 18000 imgs (27 seqs, 0 videos) | 4 (`001,002,005,006`) | `notdrowsy` (0), `drowsy` (1) | **No** (max gap 1.067s) | **No** (clear prescription glasses only) | Frame-level full-face pipeline, head-pose EAR stability, Pitch-Comp (`C` vs `D`), clear-glasses FPR |
| UTA-RLDD | Yes | Extracted unordered .jpg images across train/val/test splits (NO raw videos) | 11787 imgs (0 videos) | Unknown (overlapping prefixes) | `active` (0), `fatigue` (1) | **No** | **No** | Static frame-level Baseline vs Early-Exit vs TFLite (`A, B`, static `G`) |
| YawDD | No | Not present locally | 0 | N/A | N/A | **No** | **No** | Unavailable locally |

## Detailed Dataset Findings & Scientific Constraints

### MRL_Eye_Dataset
- All 37 subjects appear across train, val, and test splits (random image split, not subject-independent).
- Single-eye crops only: cannot evaluate MediaPipe face landmarks, EAR, MAR, solvePnP head pose, or temporal timers.
- Filename glasses=1 denotes transparent eyeglasses / rims visible under NIR illumination, NOT dark sunglasses.
- **Split Counts:** `{'train/awake': 25770, 'train/sleepy': 25167, 'val/awake': 8591, 'val/sleepy': 8389, 'test/awake': 8580, 'test/sleepy': 8390}`
- **Test Metadata (`n=16,970`):** glasses={'0': 12154, '1': 4816}, lighting={'0': 10756, '1': 6214}.

### NTHU_DDD
- Only subsampled .jpg frames exist (frame-index gaps of 1 to 32 frames, max 1.067 s at 30 FPS); CANNOT be treated as continuous 30 FPS video.
- Consequently, continuous temporal metrics (FA/hr, Detection Delay, Event Recall) MUST be marked N/A.
- The 'glasses' condition across subjects 001, 002, 005, 006 consists of clear prescription glasses (valid for false-occlusion FPR testing), NOT dark sunglasses.
- Sequence 006_glasses_sleepyCombination contains drowsy ground-truth frames inside t <= 5.0 s.
- **Counts:** drowsy=9000, notdrowsy=9000; glasses=10026, noglasses=7974.
- **Frame-Gap Audit:** min=1, median=3, max=32 frame indices (max unobserved jump = 1.067 s at 30 FPS).
- **Calibration Warmup Audit:** 26/27 sequences have alert-only first 5s; drowsy inside [0..5s] found in `006_glasses_sleepyCombination`.

### UTA_RLDD
- No .mp4/.avi videos or Alert(0)/Low(5)/Drowsy(10) temporal event annotations exist on disk.
- Static unordered images only: 5s calibration, rolling 10-frame occlusion voting, Detection Delay, Event Recall, and FA/hr are NOT applicable (N/A).
- Filename batches (image_, img_c..img_k) overlap across train, val, and test folders.
- **Split Counts:** `{'train/active': 5862, 'train/fatigue': 3192, 'val/active': 912, 'val/fatigue': 912, 'test/active': 456, 'test/fatigue': 453}`

### YawDD
- **Status:** Not available locally.


## 4. Unresolved Experimental Limitations

1. No continuous full-length driving videos (.mp4/.avi) with frame-level event onset/offset timestamps exist locally for NTHU-DDD or UTA-RLDD; temporal metrics (False Alarms/hour, Detection Delay, Drowsiness Event Recall) MUST be marked N/A until continuous video datasets are acquired.
2. Extracted NTHU-DDD .jpg files are subsampled keyframes with frame-index gaps of 1 to 32 frames (max 1.067 s at 30 FPS), which breaks continuous multi-second persistence timers and prevents true temporal state-machine benchmarking.
3. Zero dark-sunglasses ground-truth samples exist in local MRL, NTHU-DDD, or UTA-RLDD subsets (NTHU-DDD 'glasses' contains clear prescription eyeglasses only). Consequently, Occlusion Detection Precision/Recall and Occluded Drowsiness Recall cannot yet be reported empirically.
4. MRL Eye Dataset train/val/test folders share all 37 subjects (random image-level split); CNN test accuracy measures within-subject generalization rather than unseen-driver generalization.
5. YawDD is absent locally, limiting dedicated oral/yawning temporal validation.
6. UTA-RLDD on disk consists of static unordered images overlapping filename batches across splits; personalized 5-second calibration (C) and temporal persistence (F/G) cannot execute on static frames.