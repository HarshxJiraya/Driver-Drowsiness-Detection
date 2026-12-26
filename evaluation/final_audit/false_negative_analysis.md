# False-Negative & Failure Mode Taxonomy (`evaluation/final_audit/false_negative_analysis.md`)

Based on **1,464 NTHU-DDD** frames (`655` drowsy, `809` alert across subjects `001, 002, 005, 006`) and **907 UTA-RLDD/test** frames (`451` fatigue, `456` active) recorded in [`phase2_nthu_telemetry.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/phase2_nthu_telemetry.csv) and [`phase2_uta_telemetry.csv`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/phase2_uta_telemetry.csv).

---

## 1. Taxonomy of Baseline False Negatives (`pad15_AND`)

### NTHU-DDD (`655` ground-truth drowsy frames; baseline `pad15_AND` missed `564 / 655 = 86.11%`)
Breaking down all **655 drowsy frames** by geometric ocular aperture (`EAR`) reveals three sharply distinct mechanisms:

| Eye Aperture Regime | Drowsy Frame Count | `pad15_AND` Recall | `sq18_AVG` Recall | Primary Mechanism of Missed Detections |
|---|---:|---:|---:|---|
| **Closed (`EAR <= 0.18`)** | `258` | **34.88%** (`90 TP / 168 FN`) | **96.12%** (`248 TP / 10 FN`) | **Pure fixable bug:** `padding=15` crop stretched to `224x224` destroys eyelid seam aspect ratio; remaining `168 FN` recover almost completely (`248/258`) with `1.8x` square crops + bilateral averaging. |
| **Transitional / Half-Lidded (`0.18 < EAR <= 0.28`)** | `274` | **0.36%** (`1 TP / 273 FN`) | **6.57%** (`18 TP / 256 FN`) | **Mixed domain gap & behavioral episodes:** Includes slow blinks, squints (`Subject 002/005` low open-eye EAR), and frames during `sleepyCombination` / `yawning` where upper lid is partially open. MRL classifier was trained primarily on clearly open vs clearly closed patches. |
| **Open (`EAR > 0.28`)** | `123` | **0.00%** (`0 TP / 123 FN`) | **0.00%** (`0 TP / 123 FN`) | **Dataset label granularity (unfixable by single-frame eye CNN):** Clip-level `drowsy` folders (`sleepyCombination`, `yawning`) include open-eye frames between microsleeps/yawns. Adding `MAR > 0.60` recovers `7` yawning frames immediately; temporal head-nodding/yawning persistence handles sequence-level drowsiness. |

### UTA-RLDD/test (`451` scored fatigue frames; baseline `pad15_AND` missed `403 / 451 = 89.36%`)

| Eye Aperture Regime | Fatigue Frame Count | `pad15_AND` Recall | `sq18_AVG` Recall | Primary Mechanism |
|---|---:|---:|---:|---|
| **Closed (`EAR <= 0.18`)** | `119` | **29.41%** (`35 TP / 84 FN`) | **81.51%** (`97 TP / 22 FN`) | Severe horizontal elongation in `896x592` frames (`padding=15` yields `~164x63` crop, `2.6x` stretch). Square `1.8x` crop recovers `+62` closed-eye frames (`100.0%` precision). |
| **Transitional (`0.18 < EAR <= 0.28`)** | `322` | **4.04%** (`13 TP / 309 FN`) | **4.35%** (`14 TP / 308 FN`) | Physically open/relaxed eyes inside clip-labeled `fatigue` videos (`UTA-RLDD` uses full-video state labels rather than eye-closure annotations). |
| **Open (`EAR > 0.28`)** | `10` | **0.00%** (`0 TP / 10 FN`) | **0.00%** (`0 TP / 10 FN`) | Wide-open eye frames during `fatigue` videos. |

---

## 2. Subject-Level Breakdown on NTHU-DDD (`pad15_AND` -> `sq18_AVG`)

| Subject | Glasses | Alert EAR Med | Drowsy EAR Med | `pad15_AND` Rec / F1 | `sq18_AND` Rec / F1 | `sq18_AVG` Rec / F1 | Notes |
|---|---|---|---|---|---|---|---|
| `001` | Yes (clear) | `0.308` | `0.299` | `20.71% / 33.72%` | `30.00% / 44.68%` | `35.71% / 49.75%` | Eyeglass glare & frames partially attenuate sleepy score. |
| `002` | No | `0.256` | `0.168` | `8.43% / 15.22%` | `46.99% / 53.79%` | `60.24% / 52.08%` | Major recovery (`+51.81 pp` rec), strong yaw/nodding asymmetry. |
| `005` | Mix | `0.254` | `0.197` | `20.37% / 33.33%` | `45.19% / 60.85%` | `46.67% / 61.76%` | Narrow baseline EAR (`0.254`), steep yaw (`-35.1°`), high pitch (`+11.4°`). |
| `006` | Yes (clear) | `0.305` | `0.252` | **`0.00% / 0.00%`** | `18.52% / 29.27%` | `24.69% / 35.87%` | Zero recall fixed cleanly without glasses occlusion false trigger. |

---

## 3. False-Positive & False-Occlusion Mechanisms

1. **Legitimate Single-Frame Blinks Marked as `FP` (`EAR <= 0.18` inside `notdrowsy`):**  
   In `phase2_deep_analysis.json`, NTHU `notdrowsy` has `99` frames with `EAR <= 0.18` (natural blinks in `nonsleepyCombination`, e.g., [`fp_0_001_ear0.13_p15_0.66_0.98_psq_0.96_0.96.png`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit/samples/fp_0_001_ear0.13_p15_0.66_0.98_psq_0.96_0.96.png)). The eye CNN is *supposed* to classify blinks (`0.15-0.30s`) as closed eyes; the **temporal persistence filter** (`> 1.5s–2.0s`) suppresses these in sequential video evaluation.
2. **Dim Cabin Luminance Misclassified as Sunglasses (`14.99%` on UTA-RLDD/test):**  
   `UTA-RLDD/test` contains unoccluded dark-cabin footage (`eye_mean = 44.8`), triggering `OcclusionDetector` solely because global pixel brightness is low, even though facial skin luminance is also proportionally dark (`face_skin_mean = 91.77`, ratio `0.512` vs `< 0.40` for dark lenses).
3. **Downward Camera Pitch Foreshortening (`pitch < -10°`):**  
   On `n=51` frames with `pitch < -10°`, alert median EAR drops to `0.165` vs `0.284` frontal (`FPR = 70.59%` without pitch-compensated threshold adjustment), confirming the value of pitch compensation paired with relative baseline calibration.
