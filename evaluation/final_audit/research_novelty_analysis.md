# Phase 2 (Task 8) — Literature Review & Research Novelty Analysis

**Objective:** Evaluate how our Driver Drowsiness Detection architecture relates to prior peer-reviewed work, clearly separating (1) existing individual techniques, (2) established combinations in literature, and (3) the specific engineering and algorithmic contributions of this system—without unverified claims of being "first" or universal "SOTA."

---

## 1. Comparative Literature Table

| # | Paper Title | Authors | Year | Dataset(s) | Architecture / Pipeline | Geometric Features | Deep Model | Adaptive Inference Mechanism | Personalization | Edge Deployment | Main Limitation | Source / DOI |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | *Real-Time Eye Blink Detection using Facial Landmarks* | T. Soukupová & J. Čech | 2016 | 300-VW, Eyeblink8, ZJU | Landmarks -> EAR -> Linear SVM over temporal window | 6-pt EAR | None (Linear SVM) | Always-on geometry | None | CPU (~50+ FPS) | Fixed scalar / window without CNN visual confirmation; vulnerable to spectacles & off-axis glare | CVWW 2016 (CTU Prague / semanticscholar) |
| 2 | *Driver Drowsiness Detection via a Hierarchical Temporal Deep Belief Network* | C.-H. Weng, Y.-H. Lai & S.-H. Lai | 2016 | **NTHU-DDD** | Multi-part DBN / HT-DBN + HMM | None (end-to-end facial parts) | Deep Belief Network | Always-on neural network | None | Desktop GPU | High compute cost; offline sequence-heavy design not suited for bare CPU edge nodes | ACCV 2016 / `10.1007/978-3-319-54526-4_9` |
| 3 | *Real-Time Driver Drowsiness Detection for Embedded System Using Model Compression of DNNs* | B. Reddy et al. | 2017 | Custom driving dataset | Face/eye ROI + Multi-stream Compressed CNN | None | Custom Compressed 4-stream CNN | Always-on (static compressed) | None | Embedded GPU (Jetson TK1, ~15–20 FPS) | Always-on CNN cost on every frame; no geometric early-exit or pose compensation | IEEE CVPRW 2017 / `10.1109/CVPRW.2017.59` |
| 4 | *Pupil Localization using Geodesic Distance* (**MRL Eye Dataset**) | R. Fusek | 2018 | **MRL Eye** (84,898 IR eye images) | Eye-patch pupil localization & eye-state benchmark | Geodesic distance | None (classical) | Always-on | None | CPU | Single-eye NIR patches only; no temporal face/pose cues or driving dynamics | ISVC 2018 / `http://mrl.cs.vsb.cz/eyedataset` |
| 5 | *A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection* (**UTA-RLDD**) | R. Ghoddoosian, M. Galib & V. Athitsos | 2019 | **UTA-RLDD** (60 subj, 30h video, `0/5/10`) | Blink feature sequence -> HM-LSTM | Blink duration/freq/EAR | Hierarchical Multiscale LSTM | None (temporal LSTM) | Implicit relative blink normalization | Desktop | Focuses on long-horizon blink patterns; lacks visual eye CNN confirmation or occlusion fallback | IEEE CVPRW 2019 / `10.1109/CVPRW.2019.00027` |
| 6 | *Driver Fatigue Detection Systems: A Review* | G. Sikander & S. Anwar | 2019 | Survey (NTHU, etc.) | Comparative taxonomy: vehicular, physiological, behavioral | EAR, PERCLOS, Head pose | CNN, DBN, RNN overview | Identifies compute vs robustness gap | Notes inter-subject variance as open problem | Discusses real-time constraints | Survey paper; notes lack of unified occlusion + personalization + low-CPU pipelines | IEEE T-ITS 2019 / `10.1109/TITS.2018.2868499` |
| 7 | *JHPFA-Net: Joint Head Pose and Facial Action Network for Driver Yawning Detection Across Arbitrary Poses* | Y. Lu, C. Liu, F. Chang, H. Liu & H. Huan | 2023 | YawDD, NTHU-DDD | Multi-task pose + facial action CNN | Explicit head pose features | JHPFA-Net | Always-on CNN | None | GPU | Heavy CNN always active; does not address adaptive early-exit CPU skipping | IEEE T-ITS 2023 |
| 8 | *Adaptive Eye Aspect Ratio Technique for Drowsiness Detection System* | A. Suhendar et al. | 2023 | Custom test video | Facial landmarks + directional vector adaptive EAR | Pose/vector-adjusted EAR | None | Threshold adaptation | Adaptive vector EAR | CPU | Purely geometric; misses ambiguous partially closed eyes without CNN verification | IEEE ICONNIC 2023 / `10.1109/ICONNIC59854.2023.10467614` |
| 9 | *A Real-Time Embedded System Based on Visual Analysis of Eyes & Mouth Using CNN and MAR* | Sensors Authors | 2024 | Drowsiness benchmarks | Eye/Mouth ROI -> CNN + MAR | MAR | Custom CNN | Always-on CNN per frame | None | Embedded system | Always invokes CNN on every frame; no early-exit bypass or sunglasses detection | Sensors 2024 / `10.3390/s24196261` |
| 10 | *Detection of Driver Drowsiness Using Adaptive Eye Characteristic Ratio for Enhanced Road Safety* | P. S. Lamba et al. | 2025 | Benchmark driving faces | Personalized / adaptive Eye Characteristic Ratio | Adaptive ECR | None (classical/ML) | Threshold adaptation | Driver calibration | CPU | Geometry-only approach remains sensitive to squinting/blur without CNN refinement | IEEE Access 2025 / `10.1109/ACCESS.2025.3566981` |
| 11 | *EffRes-DrowsyNet: Hybrid EfficientNetB0 and ResNet50 for Driver Drowsiness* | MDPI Authors | 2025 | MRL Eye Dataset | Hybrid EfficientNetB0 + ResNet50 ensemble | None | EfficientNetB0 + ResNet50 | Always-on heavy backbone | None | GPU / high-compute | Combining B0 + ResNet50 increases FLOPs; no early-exit, head pose, or temporal fallback | MDPI 2025 (EffRes-DrowsyNet) |
| 12 | *STFTransNet: Spatial Temporal Fusion Network for Driver Inattention* | Sensors Authors | 2025 | NTHU-DDD | MediaPipe Face Mesh -> Spatial-Temporal Transformer | Landmarks | Transformer | Always-on transformer | None | GPU | High model complexity for bare edge CPUs | Sensors 2025 / `10.3390/s25185819` |
| 13 | *Driver Monitoring System via Facial Landmarks and Deep Learning* | T. Zambrano et al. | 2026 | Benchmark driving faces | MediaPipe 468 landmarks + MobileNetV2 | EAR, MAR, gaze, pose | MobileNetV2 | Parallel hybrid | None | Real-time CPU/Edge | Runs CNN continuously without geometry-gated early exit or photometric occlusion switch | Sensors 2026 / `10.3390/s26030889` |
| **Ours** | **Proposed Adaptive & Occlusion-Resilient System** | **This Work** | **2026** | **MRL, NTHU-DDD, UTA-RLDD** | **MediaPipe 478 -> Pose/Occlusion/Calib -> Gated EfficientNetB0 -> State Machine** | **EAR, MAR, solvePnP Pitch/Yaw/Roll** | **EfficientNetB0 (TFLite XNNPACK)** | **Geometry-guided conditional CNN bypass (invoked only when `EAR <= EAR_dyn` & non-occluded)** | **Unsupervised 5s driver baseline (`EAR, MAR`) + pitch scaling** | **CPU-only TFLite + XNNPACK** | **Lacks empirical dark-sunglasses validation & continuous .mp4 video evaluation; low-light shadow vulnerability in static occlusion heuristic** | *This Repository* |

---

## 2. Granular Decomposition of Technical Novelty

### 2.1 Existing Individual Techniques (Prior Art)
- **EAR & MAR ratios:** Standard landmark ratios introduced by Soukupová & Čech (2016) and widely used in MediaPipe/dlib pipelines.
- **EfficientNet-B0 & Transfer Learning:** Established lightweight ImageNet architecture adapted to MRL Eye Dataset classification in multiple 2023–2025 papers.
- **Perspective-n-Point (`cv2.solvePnP`) Head Pose:** Classical 2D-to-3D head orientation estimation from 6 facial landmarks.
- **TFLite + XNNPACK CPU Delegation:** Standard TensorFlow edge deployment runtime.
- **Multi-cue temporal counters:** Conventional consecutive-duration timers on eye closure, yawning, and nodding.

### 2.2 Existing Combinations in Literature
- **Landmarks (MediaPipe / dlib) + Lightweight CNN (MobileNet / EfficientNet):** Commonly deployed either sequentially on every closed/suspicious segment or in parallel two-stream ensembles (e.g., Reddy 2017; Sensors 2024; Zambrano et al. 2026).
- **Personalized EAR calibration / pose-adjusted EAR:** Addressed geometrically in adaptive-EAR papers (Suhendar et al. 2023; Lamba et al. 2025).
- **Mouth + Head-pose secondary cues:** Recognized in survey/occlusion literature as alternatives when eye detection fails.

### 2.3 Potentially Distinctive System-Level Contributions of This Work
What distinguishes this architecture from standard "always-on CNN" or "pure geometric EAR" hybrids is the **tight coupling of four lightweight mechanisms inside one conditional compute graph**:

1. **Personalized + Pose-Compensated Geometry as a Conditional Compute Gate (Early-Exit):** Rather than using a deep multi-exit CNN or invoking EfficientNet-B0 on 100% of frames, the system uses an **adaptive geometric boundary** ($\text{EAR}_{\text{dyn}}(\text{pitch})$ calibrated over a 5 s alert baseline) to skip batched neural inference during unambiguous open-eye driving, invoking TFLite EfficientNet-B0 strictly on suspicious/ambiguous eye states. *(Value hinges on empirical verification in Phase 2–4 that Recall is preserved while cutting CNN invocations by ~60–85%.)*
2. **Photometric Periocular Switch for Ocular-to-Non-Ocular State-Machine Reconfiguration:** Instead of feeding occluded dark eye regions into the eye CNN or failing silently, a lightweight photometric check switches the temporal state machine from `FULL_VISION` to `OCCLUDED_FALLBACK` (explicitly bypassing the eye CNN and prioritizing head-nodding + yawning + compound droop-yawn cues). *(Phase 2 Task 5 shows this heuristic must be face-brightness normalized to avoid false activations in dark nighttime cabins, and real dark-sunglasses datasets remain a prerequisite for claiming occlusion accuracy.)*
3. **End-to-End CPU-Only XNNPACK Edge Deployment (`~454 MB` peak RSS):** Paired `(2, 224, 224, 3)` eye-crop batching inside TFLite XNNPACK yields multi-fold per-inference speedup and lower RAM than Keras, making real-time CPU deployment practical without discrete GPUs.

### 2.4 Honest Novelty Boundaries (What Must NOT Be Claimed)
- **Do NOT claim** "first hybrid EAR+CNN system", "novel backbone architecture", or "SOTA accuracy on NTHU-DDD/UTA-RLDD".
- **Do NOT claim** validated dark-sunglasses robustness or validated continuous-video temporal `FA/hr` without supporting video datasets.
- **Position accurately** as an *efficiency-oriented systems & conditional-inference integration* unifying personalized pose-compensated early-exit gating, multi-cue temporal confirmation, and CPU-optimized TFLite execution—supported by transparent A–G component ablations.
