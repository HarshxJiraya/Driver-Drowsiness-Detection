# Final Recall & False-Negative Stage Investigation (`evaluation/final_audit/final_recall_investigation.md`)

**Objective:** Reconcile why visually closed-eye CNN recall (`96.12%` in Phase 2, `85.47%` in full 18k) differs sharply from overall full-system NTHU-DDD recall (`42.40%` Config D/E; `9.15%` Config F/G) and UTA-RLDD recall (`24.94%` test; `24.89%` val), trace every single False Negative across pipeline stages without altering labels, and test any candidate decision threshold adjustment strictly on held-out validation data (`UTA-RLDD/val`, `n=1,824`).

---

## 1. Exact Definition of the Four Recall Numerators & Denominators

| Reported Recall | Dataset Scope | Included Frames / Subset Filter | TP / Positives | What It Actually Measures |
|---|---|---|---|---|
| **96.12%** | Phase 2 NTHU 8-seq (`n=1,464`, stride=4) | Visually closed drowsy subset **only** (`EAR <= 0.18`) | `248 / 258` | Eye CNN (`MRL_fineTuned.tflite` + `1.8x` square crop + `avg>=0.5`) accuracy on genuinely closed eyes |
| **85.47%** | Full 27-seq NTHU 18k (`n=16,756` post-5s) | Visually closed drowsy subset **only** (`EAR <= 0.18`) under full Config D/E | `3,554 / 4,158` | Eye CNN recall across *all* 27 sequences (`EAR <= 0.18`), including hard off-yaw/yawn/blur transitions |
| **42.40%** | Full 27-seq NTHU 18k (`n=16,756` post-5s) | **All EAR regimes** (`EAR <= 0.18` + `0.18..0.28` + `> 0.28`) under frame-level Config D/E | `3,812 / 8,991` | Frame-level recall against NTHU **clip-level** `drowsy` folder labels |
| **24.94%** | Complete `UTA-RLDD/test` (`n=909`, `907` faces) | **All EAR regimes** (`119` closed at `81.51%`, `322` transitional, `10` open, `2` no-face) | `113 / 453` | Frame-level recall against UTA **video-level** `fatigue` folder labels |
| **9.15%** | Full 27-seq NTHU 18k (`n=16,756` post-5s) | **All EAR regimes** under Config F/G temporal timers (`>2.0s` eye / `>3.0s` yawn + `>1.5s` confirm) | `823 / 8,991` | Frame-level recall after multi-second persistence filtering on `.jpg` keyframe sequences (`1–32` frame gaps) |

---

## 2. Stage-by-Stage Trace of Every False Negative (Full 18k NTHU & Complete UTA-RLDD/test)

Data source: [`prepub_forensics.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/prepub_forensics.json)

### 2.1 Full NTHU-DDD Config D/E (`5,179` Total False Negatives out of `8,991` Post-5s Drowsy Frames)
| Pipeline Stage Where Sample Dropped | FN Count | % of All NTHU FNs | Root Mechanism |
|---|---:|---:|---|
| **1. Face Detection (`MediaPipe`)** | `11` | `0.21%` | Severe head turn / frame drop where no face landmarks were returned |
| **2. Occlusion Gate (`OcclusionDetector`)** | `0` | `0.00%` | Fixed cleanly (`0%` false sunglasses triggers across all 27 NTHU sequences) |
| **3a. Early-Exit Gate Missed True CNN Sleepy** | `119` | `2.30%` | `EAR > EAR_dyn` skipped frames that CNN *would* have predicted `Sleepy` (vs. `59` FPs prevented in `A vs B`) |
| **3b. Early-Exit Skipped & CNN Also Awake** | `2,376` | `45.88%` | Geometrically open eyes (`EAR > EAR_dyn`) inside clip-labeled `drowsy` folders where CNN agrees `Awake` |
| **4a. Soft Fusion `min(pL,pR) < 0.25` Gate** | `102` | `1.97%` | Mean `(pL+pR)/2 >= 0.50` but one eye strongly `< 0.25` |
| **4b. Unilateral Asymmetric Eye Prediction** | `251` | `4.85%` | One eye `>= 0.50`, other eye awake so average `< 0.50` (off-axis yaw shadowing) |
| **4c. CNN Borderline (`0.30 <= avg < 0.50`)** | `107` | `2.07%` | Half-lidded / squinting eyes right below the `0.50` decision boundary |
| **4d. CNN Confident `Awake` (`avg < 0.30`)** | `2,213` | `42.73%` | Invoked CNN (`EAR <= EAR_dyn`), yet both eyes appear open/semi-open to EfficientNet-B0 |
| **Total Config D/E FNs Verified** | **`5,179`** | **`100.00%`** | **`88.61%` (`3b + 4d = 4,589`) fail because eyes are visually open/squinting (`EAR > 0.18`), NOT because of threshold bugs** |

Breaking Config D/E NTHU performance down by geometric eye regime (`EAR` band) proves the structural ceiling:
- **Closed (`EAR <= 0.18`, `n=5,907`):** Recall = **`85.47%` (`3,554 / 4,158`)**, Precision = `73.10%`
- **Transitional (`0.18 < EAR <= 0.28`, `n=6,487`):** Recall = **`6.05%` (`203 / 3,353`)**, Precision = `45.93%`
- **Open (`EAR > 0.28`, `n=4,147`):** Recall = **`3.74%` (`55 / 1,469`)** (triggered via `MAR` yawning)

### 2.2 Full NTHU-DDD Temporal Config F/G (`8,168` FNs out of `8,991` Post-5s Drowsy Frames)
| Failure Stage in Config G | FN Count | % of G FNs | Explanation |
|---|---:|---:|---|
| **Already negative at frame-level Config D** | `5,070` | `62.07%` | Visually open/semi-open frames within clip-labeled drowsy segments |
| **Face undetected** | `11` | `0.13%` | Undetected face |
| **Eye closure `<= 2.0 s` or broken by `.jpg` keyframe gap** | `2,295` | `28.10%` | Natural short drowsy blinks, early segment frames (`t < 2s`), and keyframe gaps (`1–32` frames = up to `1.067 s > 0.20 s` grace) |
| **Additive `drowsiness_duration <= 1.5 s` confirmation filter** | `610` | `7.47%` | Passed `prolonged_eye_closure (> 2.0 s)` yet rejected during the extra `1.5 s` delay (`3.5 s` effective total) |
| **Yawn `<= 3.0 s` or broken gap** | `182` | `2.23%` | Oral cues shorter than `3.0 s` continuous duration or broken across `.jpg` gaps |

### 2.3 Complete `UTA-RLDD/test` (`340` Total FNs out of `453` Fatigue Frames)
- **No face detected:** `2` (`0.59%`)
- **Early-exit (`EAR > 0.28`):** `7` (`2.06%`)
- **Soft fusion `min < 0.25` / asymmetric (`4a + 4b + 4c`):** `3 + 16 + 8 = 27` (`7.94%`)
- **CNN confident `Awake` (`avg < 0.30`):** **`304` (`89.41%`)**!
- **By EAR regime:** `306 / 338` (`90.53%`) of detected fatigue FNs lie in `0.18 < EAR <= 0.28` (semi-open relaxed eyes in video-level `fatigue` clips, where `UTA-RLDD` reflects PERCLOS/blink-rate fatigue rather than continuous eye closure).

---

## 3. Validation-Only Check (`data/UTA-RLDD/val`, `n=1,824` Disjoint Images)

Before touching or re-tuning any test threshold, we evaluated threshold & fusion variations strictly on **`data/UTA-RLDD/val`** ([`val_only_sweep.json`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/val_only_sweep.json), `912` active + `912` fatigue):

| Candidate Rule on `UTA-RLDD/val` (`n=1,824`) | Precision | Recall | F1 | FPR | Conclusion |
|---|---:|---:|---:|---:|---|
| **`current_default` (`t_open=0.28, avg>=0.50 & min>=0.25`)** | `99.56%` | `24.89%` | `39.82%` | `0.11%` | **Matches untouched `test` (`24.94%` rec, `39.93%` F1)** |
| `higher_exit_0.32` (`t_open=0.32`) | `98.70%` | `24.89%` | `39.75%` | `0.33%` | Zero TP gain (`227`), 3x more FPs (`1->3`) |
| `always_on_no_exit` (`CNN 100%`) | `98.70%` | `24.89%` | `39.75%` | `0.33%` | Zero TP gain (`227`), 3x more FPs |
| `no_min_gate` (`avg >= 0.50`) | `99.58%` | `26.21%` | `41.49%` | `0.11%` | Marginal `+12` TPs (`+1.32 pp`); increases NTHU yaw FPR (`+3.3 pp` in Phase 2) |
| `relaxed_prob_0.40` (`avg >= 0.40`) | `99.62%` | `28.84%` | `44.73%` | `0.11%` | Still leaves `71.16%` (`649`) FNs — majority are `avg < 0.30` open eyes |
| `or_fusion` (`max >= 0.50`) | `99.64%` | `30.04%` | `46.17%` | `0.11%` | Still misses `70.0%` (`638`) while risking asymmetric FPs (`17.92%` NTHU Phase 2) |

**Scientific Decision:** Do **not** alter `t_open=0.28`, `0.50`, or `min>=0.25` to chase 1–5% frame recall. Both validation (`24.89%`) and untouched test (`24.94%`) confirm the recall gap is a **dataset label-granularity ceiling** (clip/video behavioral state labels vs. static frame ocular closure + subsampled `.jpg` gaps), **not** a tunable threshold defect.
