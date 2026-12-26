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
