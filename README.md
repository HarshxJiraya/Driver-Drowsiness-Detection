# Context-Aware & Occlusion-Resilient Driver Vigilance System

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow Lite](https://img.shields.io/badge/Inference-TFLite%20XNNPACK-orange.svg)](https://www.tensorflow.org/lite)
[![MediaPipe](https://img.shields.io/badge/Face%20Mesh-MediaPipe%20478%20Landmarks-green.svg)](https://developers.google.com/mediapipe)
[![Status](https://img.shields.io/badge/Tests-100%25%20Passing-brightgreen.svg)]()

A high-performance, real-time driver fatigue and drowsiness monitoring architecture designed for edge devices. Combines geometric aspect ratios, deep CNN inference, 3D head pose estimation, personalized baseline self-calibration, and periocular occlusion detection.

---

## Key Architectural Highlights

1. **Personalized Dynamic Self-Calibration (Option 1)**
   - Computes driver-specific resting baseline distributions ($\mu_{\text{EAR}}, \sigma_{\text{EAR}}, \mu_{\text{MAR}}$) during an initial startup window (default: 5.0s).
   - Eliminates ethnical/geometric bias from fixed scalar thresholds.
   - Adjusts EAR thresholds dynamically based on real-time 3D head pitch to prevent false positives when tilting the head downwards toward the road/speedometer.

2. **3D Head Pose & Nodding Dynamics (Option 1 & 4)**
   - Solves Perspective-n-Point (`cv2.solvePnP` with RQ decomposition) over 6 canonical anthropometric 3D landmarks.
   - Computes continuous Pitch, Yaw, and Roll Euler angles.
   - Detects head nodding (downward pitch droop $> 12^\circ$ lasting $\ge 1.2\text{s}$) to catch driver microsleep episodes.

3. **Periocular Occlusion & Sunglasses Robustness (Option 4)**
   - Photometric variance and luminance analysis detects dark sunglasses or tinted lenses without deep model overhead.
   - Automatically shifts the system into **Occlusion Fallback Mode**, deactivating ocular metrics and enforcing secondary monitoring via 3D head nodding and mouth aspect ratio (yawn frequency/duration).

4. **Cascaded Early-Exit Neural Classification**
   - High-confidence open eyes (`avg_ear > ear_thresh`) bypass neural inference entirely in $0.02\text{ms}$.
   - Suspicious eye states execute a single batched forward pass `(2, 224, 224, 3)` through an EfficientNetB0-based TFLite model accelerated with XNNPACK on CPU (99.06% accuracy on MRL Eye Dataset).

5. **Universal Multi-Platform Audio Alerting**
   - Non-blocking asynchronous daemon thread supporting native Windows `winsound`, macOS `afplay`, Linux/Raspberry Pi `aplay`/`paplay`, and synthetic sinusoidal WAV generation.

---

## System Flowchart

```
Frame Capture (Threaded DirectShow)
       │
       ▼
MediaPipe Face Landmarker (478 3D Landmarks)
       │
       ├───► 3D Head Pose (Pitch, Yaw, Roll via solvePnP) ──► Nodding Dynamics
       │
       ├───► Geometric Extraction (Bilateral EAR & MAR)
       │
       ├───► Periocular Analysis ──► Sunglasses Detected?
       │                                │
       │                ┌───────────────┴───────────────┐
       │                ▼ (Yes)                         ▼ (No)
       │     [OCCLUSION FALLBACK]               [FULL VISION MODE]
       │     • Bypass Eye CNN                   • Dynamic Pitch-Compensated EAR
       │     • Monitor Yawn Duration/Freq       • EAR Gating: Open Eye Bypass (0.02ms)
       │     • Monitor 3D Head Nodding          • Batched TFLite CNN Inference
       │                │                               │
       └────────────────┴───────────────┬───────────────┘
                                        ▼
                         Temporal Multi-Cue State Machine
                                        │
                               ┌────────┴────────┐
                               ▼                 ▼
                          Status: Awake    Status: Drowsy
                          (Alarm Off)      (Asynchronous Audio Alarm)
```

---

## Directory Structure

```
.
├── main.py                     # Main application entrypoint
├── model/
│   ├── face_landmarker.task    # MediaPipe 478 3D landmark model
│   ├── MRL_fineTuned.tflite    # Quantized/Optimized TFLite CNN (~4.7 MB)
│   └── MRL_fineTuned.keras     # Full Keras model (~43.5 MB)
├── src/
│   ├── head_pose.py            # 3D Head Pose & Nodding dynamics tracker
│   ├── calibration.py          # Adaptive personalized baseline calibrator
│   ├── occlusion.py            # Periocular sunglasses / occlusion detector
│   ├── drowsiness_logic.py     # Multi-cue temporal state machine
│   ├── eye_detection.py        # Geometric EAR & eye bounding box crops
│   ├── eye_inference.py        # Batched TFLite paired eye classifier
│   ├── face_detection.py       # MediaPipe video-mode landmarker wrapper
│   ├── yawn_detection.py       # Mouth Aspect Ratio (MAR) calculator
│   ├── video_stream.py         # Threaded zero-latency camera capture
│   └── alarm.py                # Cross-platform non-blocking audio alarm
└── test/
    ├── head_pose_test.py       # PnP and nod unit tests
    ├── calibration_test.py     # Calibration & dynamic threshold tests
    ├── occlusion_test.py       # Sunglasses photometric detector tests
    ├── drowsiness_logic_test.py# Multi-cue temporal logic tests
    ├── eye_inference_test.py   # Batched CNN inference & latency benchmark
    └── run_all_tests.py        # Test runner verifying all suites
```

---

## Getting Started

### Installation
```bash
pip install opencv-python mediapipe tensorflow numpy
```

### Running Live Detection
```bash
# Run with live webcam and adaptive calibration
python main.py

# Select camera device index 0
python main.py --camera 0

# Run with 3D head pose orientation axes rendered on the nose tip
python main.py --show-axes

# Run on a recorded video file
python main.py --source demo.mp4

# Run with static thresholds (disable self-calibration)
python main.py --no-calib

# Silent mode (no audio alarm)
python main.py --no-alarm
```

### Running Test Suites
```bash
python test/run_all_tests.py
```

---

## Research Paper Contributions

This codebase directly implements the novel framework:
> *"A Context-Aware and Occlusion-Resilient Driver Vigilance Framework via Dynamic Early-Exit Cascades and 3D Pose Dynamics"*

- **Contribution 1:** Self-calibrating personalized baseline eliminating fixed-threshold demographic bias.
- **Contribution 2:** Pose-compensated dynamic EAR thresholding preventing false eye-closure triggers during downward head tilt.
- **Contribution 3:** Multi-modal fail-safe fallback preserving detection capability when primary ocular cues are blocked by sunglasses.
- **Contribution 4:** Edge-optimized pipeline sustaining 30+ FPS on CPU via cascaded early-exit TFLite inference.
