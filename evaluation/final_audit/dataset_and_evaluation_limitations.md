# Dataset Availability, Scientific Suitability & Evaluation Limitations

This document records the exact empirical properties and scientific constraints of every dataset present in the workspace as verified by `evaluation/dataset_audit.py`.

---

## 1. Local Dataset Inventory & Suitability Matrix

| Dataset | Format on Disk | Total Units / Samples | Subject Info & Split Isolation | Labels & Meaning | Continuous Temporal Valid? | Dark Sunglasses Available? | Scientifically Valid Use Cases |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **MRL Eye Dataset** (`data/train`, `val`, `test`) | Single-eye NIR `.png` crops (`~81×81` to `~86×86`, 3 channels) | **84,887 images** (`50,937` train / `16,980` val / `16,970` test) | **37 subjects (`s0001`–`s0037`); ALL 37 overlap across `train`, `val`, and `test`** (random image-level split) | `awake` (0) vs `sleepy` (1); filename metadata encodes glasses (`0/1`), eye state, lighting (`0/1`) | **No** | **No** (clear glasses rims under NIR only) | Within-subject eye-CNN evaluation; subject-independent re-evaluation when regrouped by subject ID (`s0001..s0025` vs `s0032..s0037`); Keras vs TFLite parity |
| **NTHU-DDD** (`data/NTHU-DDD`) | Subsampled extracted `.jpg` keyframes (`640×480`, 0 raw videos) | **18,000 images** (`9,000` drowsy, `9,000` notdrowsy), `27` reconstructed sequences | **4 subjects** (`001`: 5,213; `002`: 4,992; `005`: 5,953; `006`: 1,842); off-axis camera yaw (~`-28°` to `-38°`) | Clip/interval behavioral labels: `notdrowsy` (0) vs `drowsy` (1) across `sleepyCombination`, `slowBlinkWithNodding`, `yawning`, `nonsleepyCombination` | **No** (frame-index gaps of `1`–`32`, median `3` = `100 ms`, max = `1.067 s` at 30 FPS) | **No** (`10,026` clear prescription glasses frames; eye grayscale med `54.1–124.0`, std `22.0–66.2`) | Full-face pipeline frame-level ablation (**A–E**), head-pose EAR stability, pitch compensation (`C` vs `D`), clear-glasses false occlusion FPR |
| **UTA-RLDD** (`data/UTA-RLDD`) | Unordered extracted `.jpg` images (`896×592` sample shape, 0 raw videos) | **11,787 images** (`train`: 5,862 active / 3,192 fatigue; `val`: 912 / 912; `test`: 456 / 453) | No unique subject IDs; filename prefix batches (`image`, `image_`, `img_a`, `img_c`–`img_k`) **overlap across train/val/test** | Binary `active` (0) vs `fatigue` (1); original UTA-RLDD `0/5/10` vigilance levels absent | **No** | **No** | Static frame-level eye/mouth evaluation (**A, B, E, G**) and low-light shadow robustness audit |
| **YawDD** | Not present on disk | 0 | N/A | N/A | N/A | N/A | Unavailable locally |

---

## 2. Critical Scientific Constraints

1. **Prescription Glasses ≠ Dark Sunglasses:** Inspection of eye-crop luminance and spatial standard deviation confirms that NTHU-DDD `glasses` subjects (`001, 002, 005, 006`) wear transparent prescription eyewear (eyes visibly sharp behind lenses). These frames test *false-occlusion specificity (FPR)*, NOT *dark-sunglasses occlusion recall*. True dark-sunglasses evaluation requires acquiring/recording occluded driving clips.
2. **Temporal Metrics Must Remain `N/A` on Sparse/Static Datasets:**
   - Because local `NTHU-DDD` `.jpg` sequences have irregular missing-frame intervals up to `1.067 s` and `UTA-RLDD` consists of shuffled static frames, multi-second persistence timers (`2.0 s` eye closure, `3.0 s` yawn, `1.2 s` nod + `1.5 s` confirmation) cannot be validly benchmarked against continuous ground-truth driving events.
   - Therefore, **False Alarms/hour (`FA/hr`)**, **Detection Delay (`s`)**, and **Event Recall (`%`)** are strictly marked **`N/A`** across local image datasets.
3. **Behavioral Episode Labels vs. Eye-State Frame Predictions:** In `NTHU-DDD` (`sleepyCombination`, `slowBlinkWithNodding`, `yawning`) and `UTA-RLDD` (`fatigue`), positive labels denote clip/behavior intervals (including yawning, slow-blink recovery, and drowsy open-eye transition frames) rather than exclusively `eyes closed` keyframes. A pure frame-level eye-state classifier therefore faces a structural ceiling unless yawning, nodding, and temporal evidence are properly fused.
4. **Calibration Warmup Violation in `006_glasses_sleepyCombination`:** Across the 27 NTHU-DDD sequences, `26/27` have alert-only (`notdrowsy`) frames throughout `[0.0s, 5.0s]`. Only `006_glasses_sleepyCombination` begins with `drowsy` frames inside `[0.0s, 5.0s]`. All offline evaluations exclude `[0.0s, 5.0s]` from metric scoring across all configs A–G to prevent warmup contamination and preserve identical test samples.
5. **MRL Within-Subject Train/Test Overlap:** Published `99.06%` Keras test accuracy (and our reproduced `MRL data/test` score) evaluates random held-out images from the **same 37 drivers** seen during training, not unseen-driver generalization.
