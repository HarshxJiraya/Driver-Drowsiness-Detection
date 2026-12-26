# Context-Aware & Occlusion-Resilient Driver Vigilance System

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow Lite](https://img.shields.io/badge/Inference-TFLite%20XNNPACK-orange.svg)](https://www.tensorflow.org/lite)
[![MediaPipe](https://img.shields.io/badge/Face%20Mesh-MediaPipe%20478%20Landmarks-green.svg)](https://developers.google.com/mediapipe)
[![Status](https://img.shields.io/badge/Tests-100%25%20Passing-brightgreen.svg)]()

A lightweight, CPU-friendly driver drowsiness and distraction monitoring system combining geometric ocular/oral ratios (`EAR`, `MAR`), EfficientNet-B0 eye-state classification, `solvePnP` 3D head pose estimation, robust self-calibration (`Median/MAD`), and facial-skin-normalized periocular occlusion detection.
Deploy Link - https://driver-drowsiness-detection-n4ud.onrender.com/

---

## Key Architectural Features

1. **Aspect-Ratio-Preserving Eye ROI Extraction (`src/eye_detection.py`)**
   - Extracts proportional square eye crops (`1.8x` inter-canthal width) centered on MediaPipe ocular landmarks, preventing vertical eyelid stretch distortion and lifting closed-eye (`EAR <= 0.18`) CNN recall from `34.88% -> 96.12%` on NTHU-DDD and `29.41% -> 81.51%` on UTA-RLDD.

2. **Robust Personalized Self-Calibration & Camera-Tilt Compensation (`src/calibration.py`)**
   - Learns driver-specific resting baselines (`Median` & scaled `MAD` of `EAR`, `MAR`, plus neutral `baseline_pitch`) during an initial `5.0s` startup window (`ear > 0.10`, `min_samples=30`).
   - Adjusts `EAR` thresholds dynamically under downward 3D head pitch (`solvePnP` + RQ decomposition) and normalizes head-nod angles against the calibrated neutral camera mount pitch.

3. **Facial-Skin-Normalized Periocular Occlusion Fallback (`src/occlusion.py`)**
   - Combines eye-region intensity, spatial variance, and dark-pixel ratio with forehead/cheek skin normalization (`eye_mean / face_skin_mean < 0.42`) across a 10-frame sliding vote.
   - Eliminates dim-cabin false triggers (`14.99% -> 0.00%` on `UTA-RLDD/test`, `0.00%` across `10,026` clear-glasses frames on `NTHU-DDD`) and falls back to 3D head-nodding + yawning when dark sunglasses occlude the eyes.

4. **Geometry-Guided Early-Exit & Glitch-Tolerant State Machine (`src/eye_inference.py`, `src/drowsiness_logic.py`)**
   - Skips CNN calls (`0.02 ms` EAR gate) when eyes are geometrically open (`avg_ear > ear_thresh`), cutting full NTHU-DDD (`18,000` frames) CNN invocations by `25.79%–38.30%` (with `p = 1.06e-16` McNemar net improvement vs. Always-On CNN) and UTA-RLDD (`909` frames) CNN invocations by `32.41%`.
   - Applies soft bilateral probability fusion (`(pL+pR)/2 >= 0.50` & `min >= 0.25`) and bounded `0.20s` transient glitch hysteresis inside the temporal state machine.

5. **TFLite XNNPACK Edge Deployment & Cross-Platform Audio Alerting (`src/alarm.py`)**
   - `MRL_fineTuned.tflite` reduces model size from `41.46 MB -> 4.49 MB` (`9.2x`) and isolated peak RAM from `724.8 MB -> 454.9 MB` (`-37.2%`) while preserving `99.06%` vs. `99.07%` MRL test accuracy.

---

## Verified Experimental Benchmarks (CPU-Only Audit)

| Benchmark | Split / Scope | Configuration | Key Measured Metrics |
|---|---|---|---|
| **MRL Eye Dataset** | `data/test` (`n=16,970`, within-subject) | TFLite-XNNPACK vs. Keras | **99.06% Acc / 99.04% F1 / 0.69% FPR** (Keras: `99.07%` Acc, `99.06%` F1) |
| **MRL Subject-Independent** | Disjoint `s0032–s0037` (`n=1,586` unseen) | Linear-Head EfficientNet-B0 | **92.31% Acc / 91.21% F1 / 92.27% Rec** (`-3.91 pp` vs. overlapping split) |
| **NTHU-DDD (Complete)** | `27` seqs, `18,000` frames (`16,756` scored) | Config B / Config D–E (TFLite replay) | **71.05% Prec / 42.40% Rec / 53.11% F1**, `38.30%` CNN skip, **`0.00%`** clear-glasses false occ (`23.39` replayed FPS) |
| **NTHU-DDD (Full System G)** | `27` seqs, `18,000` frames (`16,756` scored) | Config G (+ Temporal Filter) | **67.51% Prec / 5.10% FPR** (`9.15%` frame recall due to `3.5s` timer & `.jpg` keyframe gaps) |
| **UTA-RLDD (`test`)** | Static images (`n=909`, `907` detected faces) | Config B–G (TFLite) | **100.0% Prec / 0.0% FPR / 24.94% Rec / 39.93% F1**, `32.41%` CNN skip, **`0.00%`** false occlusion (`9.64–10.02 FPS`) |

> [!NOTE]
> Full audit reports, root-cause diagnostics, statistical confidence intervals, McNemar tests, and publication plots are documented under [`evaluation/final_audit/`](file:///C:/Users/HARSH%20VARDHAN%20SHUKLA/Work%20Sapce/Drowsiness%20Detection/evaluation/final_audit). On-disk `NTHU-DDD` and `UTA-RLDD` subsets contain subsampled/static `.jpg` frames without dark sunglasses GT, so continuous temporal event metrics (`FA/hr`, `Detection Delay`, `Event Recall`) and real dark-sunglasses recall require raw continuous videos.

---

## Directory Structure

```text
.
├── main.py                     # Offline Edge entrypoint (live webcam / video + hardware alarm)
├── requirements-edge.txt       # Dependencies for offline edge execution
├── web/                        # Isolated WebSocket showcase wrapper (browser camera + Web Audio)
│   ├── app.py                  # FastAPI + WebSocket server (/ws/monitor, /health)
│   └── static/index.html       # Browser client UI & Canvas HUD
├── requirements-web.txt        # Dependencies for web/container deployment
├── Dockerfile                  # Container image for cloud web demo (HF Spaces / Render / Railway)
├── model/
│   ├── face_landmarker.task    # MediaPipe 478 3D landmark model (3.58 MB)
│   ├── MRL_fineTuned.tflite    # TFLite CNN (4.49 MB)
│   └── MRL_fineTuned.keras     # Keras model (41.46 MB)
├── src/                        # Shared core pipeline, vision, pose, calibration, occlusion, and alarm
├── notebooks/                  # EDA, training, and evaluation notebooks
├── evaluation/                 # Audited ablation harness, 18k evaluator, and final_audit reports
└── test/                       # Complete unit & integration verification suite
```

---

## Getting Started

### Track 1: Offline Edge Execution (Default)
```bash
pip install -r requirements-edge.txt
python main.py                    # Live webcam with 5s calibration & TFLite XNNPACK
python main.py --source demo.mp4  # Pre-recorded video file
python main.py --show-axes        # Render 3D head pose axes
python main.py --no-calib         # Static thresholds
```

### Track 2: Web Demo Deployment (FastAPI + WebSocket / Docker)
```bash
pip install -r requirements-web.txt
uvicorn web.app:app --host 0.0.0.0 --port 7860
```
Or via Docker:
```bash
docker build -t drowsiness-web .
docker run -p 7860:7860 drowsiness-web
```

### Running Verification Tests & Audited Evaluation
```bash
python test/run_all_tests.py
python evaluation/ablation_eval.py --uta-split test --eval-mrl --force-tflite --output-dir output/evaluation
```
