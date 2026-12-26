# Driver Drowsiness Detection — Audited Ablation & Dataset Validation Report


## 1. Hardware, Runtime & Label Verification
- **OS:** Windows-10-10.0.26300-SP0
- **CPU:** Intel(R) Core(TM) Ultra 7 155H (16 physical / 22 logical cores)
- **RAM:** 15.46 GB | Isolated Process Peak Working Set -> Keras: `724.8 MB`, TFLite: `454.9 MB`
- **Software Stack:** Python 3.11.15, TensorFlow 2.20.0, OpenCV 5.0.0, MediaPipe 1.0.1, NumPy 2.4.6
- **CPU Enforcement:** `CUDA_VISIBLE_DEVICES=-1`
- **MRL Label Mapping Check:** `verified=True` (`Awake=10/10`, `Sleepy=10/10`)
- **Latency Timing Boundary:** `time.perf_counter()` wraps MediaPipe detection -> geometric extraction -> pose/occlusion -> CNN (if invoked) -> decision logic per frame, excluding disk I/O (`cv2.imread`/`cap.read`), HUD rendering, and a 1-frame MediaPipe warmup.
- **Warmup Leakage Guard:** For temporal/sequence clips > 5s, the `[0.0s, 5.0s]` unsupervised calibration window is excluded from test scoring across **all configs A–G** so every configuration is scored on identically indexed post-warmup samples.

## 2. Configuration-Wise Ablation Results (Configs A - G)

| Dataset (Level) | Config | Backend | Scored / Total | CNN (%) | Skip (%) | Avg (ms) | P95 (ms) | FPS | Prec (%) | Rec (%) | F1 (%) | FPR (%) | TP/FP/TN/FN | FA/hr | Delay (s) | EvRec (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| UTA-RLDD (Static Frame-Level) | A | Keras | 909/909 | 100.0 | 0.0 | 156.54 | 169.7 | 6.39 | 100.0 | 24.94 | 39.93 | 0.0 | 113/0/456/340 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | B | Keras | 909/909 | 67.59 | 32.41 | 100.65 | 156.97 | 9.94 | 100.0 | 24.94 | 39.93 | 0.0 | 113/0/456/340 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | C | Keras | 909/909 | 67.59 | 32.41 | 100.44 | 149.39 | 9.96 | 100.0 | 24.94 | 39.93 | 0.0 | 113/0/456/340 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | D | Keras | 909/909 | 67.59 | 32.41 | 99.8 | 149.59 | 10.02 | 100.0 | 24.94 | 39.93 | 0.0 | 113/0/456/340 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | E | Keras | 909/909 | 67.59 | 32.41 | 100.03 | 147.86 | 10.0 | 100.0 | 24.94 | 39.93 | 0.0 | 113/0/456/340 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | F | Keras | 909/909 | 67.59 | 32.41 | 102.89 | 151.87 | 9.72 | 100.0 | 24.94 | 39.93 | 0.0 | 113/0/456/340 | N/A | N/A | N/A |
| UTA-RLDD (Static Frame-Level) | G | TFLite-XNNPACK | 909/909 | 67.59 | 32.41 | 103.74 | 153.72 | 9.64 | 100.0 | 24.94 | 39.93 | 0.0 | 113/0/456/340 | N/A | N/A | N/A |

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
UTA-RLDD & A & Keras & 909 & 100.0 & 0.0 & 156.54 & 169.7 & 6.39 & 100.0 & 24.94 & 39.93 \\
UTA-RLDD & B & Keras & 909 & 67.59 & 32.41 & 100.65 & 156.97 & 9.94 & 100.0 & 24.94 & 39.93 \\
UTA-RLDD & C & Keras & 909 & 67.59 & 32.41 & 100.44 & 149.39 & 9.96 & 100.0 & 24.94 & 39.93 \\
UTA-RLDD & D & Keras & 909 & 67.59 & 32.41 & 99.8 & 149.59 & 10.02 & 100.0 & 24.94 & 39.93 \\
UTA-RLDD & E & Keras & 909 & 67.59 & 32.41 & 100.03 & 147.86 & 10.0 & 100.0 & 24.94 & 39.93 \\
UTA-RLDD & F & Keras & 909 & 67.59 & 32.41 & 102.89 & 151.87 & 9.72 & 100.0 & 24.94 & 39.93 \\
UTA-RLDD & G & TFLite-XNNPACK & 909 & 67.59 & 32.41 & 103.74 & 153.72 & 9.64 & 100.0 & 24.94 & 39.93 \\
\bottomrule
\end{tabular}
\end{table*}
```

## 3. Component-Specific Validation Metrics

### 3.2 Occlusion Fallback & Clear-Glasses Specificity

| Dataset | Config | Fallback Activation (%) | Clear-Glasses False Occlusion (%) | Occlusion Precision | Occlusion Recall |
| :--- | :--- | ---: | ---: | :--- | :--- |
| UTA-RLDD | D | 0.0 | N/A | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |
| UTA-RLDD | E | 0.0 | N/A | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |
| UTA-RLDD | F | 0.0 | N/A | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |
| UTA-RLDD | G | 0.0 | N/A | N/A (0 dark-sunglasses GT) | N/A (0 dark-sunglasses GT) |

### 3.3 MRL Eye Dataset Standalone CNN Benchmark (`data/test`)
> [!NOTE]
> MRL data/train, val, and test share all 37 subjects (within-subject random split).

| Runtime | Samples | Acc (%) | Prec (%) | Rec (%) | F1 (%) | FPR (%) | Avg Eye Latency (ms) | Clear Glasses Acc (%) | No-Glasses Acc (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TFLite-XNNPACK | 16970 | 99.06 | 99.29 | 98.8 | 99.04 | 0.69 | 207.61 | 98.9 (n=4816) | 99.12 (n=12154) |
| Keras | 16970 | 99.07 | 99.15 | 98.96 | 99.06 | 0.83 | 388.85 | 98.94 (n=4816) | 99.12 (n=12154) |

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