from src.calibration import CalibrationManager
from src.drowsiness_logic import DrowsinessDetector
from src.eye_detection import EyeDetector, calculate_ear
from src.eye_inference import EyeInference
from src.face_detection import FaceDetector
from src.head_pose import HeadPoseEstimator
from src.occlusion import OcclusionDetector
from src.yawn_detection import calculate_mar, is_yawning


class DrowsinessPipeline:
    """
    Shared UI-agnostic per-session drowsiness detection pipeline.

    Combines MediaPipe FaceLandmarker, 3D solvePnP head pose, proportional eye cropping,
    skin-normalized sunglasses occlusion detection, adaptive calibration, early-exit TFLite
    eye classification, and multi-cue temporal state tracking.
    Used by both the offline Edge runner (main.py) and the WebSocket API (web/app.py).
    """

    def __init__(
        self,
        ear_thresh=0.28,
        mar_thresh=0.60,
        calib_time=5.0,
        enable_calibration=True,
        nod_pitch=-12.0,
        nod_time=1.2,
        eye_time=2.0,
        yawn_time=3.0,
        drowsiness_duration=1.5,
        eye_inference=None,
        verbose_calibration=True,
        face_running_mode="VIDEO",
        min_detection_confidence=0.5,
    ):
        self.ear_thresh = ear_thresh
        self.mar_thresh = mar_thresh
        self.enable_calibration = enable_calibration

        self.face_detector = FaceDetector(
            running_mode=face_running_mode,
            min_detection_confidence=min_detection_confidence,
            min_presence_confidence=min_detection_confidence,
        )
        self.eye_detector = EyeDetector(padding=15)
        self.eye_inference = eye_inference if eye_inference is not None else EyeInference()
        self.head_pose = HeadPoseEstimator(
            nod_pitch_thresh=nod_pitch,
            nod_duration_thresh=nod_time,
        )
        self.occlusion_detector = OcclusionDetector()

        self.calibrator = (
            CalibrationManager(
                calibration_duration=calib_time,
                default_ear_thresh=ear_thresh,
                default_mar_thresh=mar_thresh,
                verbose=verbose_calibration,
            )
            if enable_calibration
            else None
        )

        self.drowsiness_detector = DrowsinessDetector(
            eye_closed_threshold=eye_time,
            yawning_threshold=yawn_time,
            nod_threshold=nod_time,
            drowsiness_duration=drowsiness_duration,
        )

        self._last_timestamp_ms = -1

    def process_frame(self, frame, timestamp_sec, include_pose_axes=False):
        """
        Process a single BGR video frame and return structured telemetry.

        Parameters
        ----------
        frame : numpy.ndarray
            BGR frame from webcam, video file, or decoded WebSocket payload.
        timestamp_sec : float
            Monotonic timestamp in seconds.
        include_pose_axes : bool
            When True, attaches raw pose_data for 3D axis drawing.
        """
        frame_height, frame_width = frame.shape[:2]
        current_timestamp_ms = max(self._last_timestamp_ms + 1, int(timestamp_sec * 1000))
        self._last_timestamp_ms = current_timestamp_ms

        # 1. Detect Face Landmarks
        result = self.face_detector.detect(frame, current_timestamp_ms)
        if result is None or len(result.face_landmarks) == 0:
            return {
                "face_detected": False,
                "frame_width": frame_width,
                "frame_height": frame_height,
                "status": "NoFace",
                "trigger_reason": "No Face Detected",
                "mode": "NO_FACE",
                "is_occluded": False,
                "calibration": self._calibration_snapshot(),
            }

        face_landmark = result.face_landmarks[0]

        # 2. 3D Head Pose Estimation
        pose_data = self.head_pose.estimate_pose(face_landmark, frame_width, frame_height)
        pitch = pose_data["pitch"]
        yaw = pose_data["yaw"]
        roll = pose_data["roll"]

        # 3. Geometric Feature Extraction (EAR, Eye Crops, MAR)
        left_ear, right_ear, avg_ear = calculate_ear(face_landmark, frame_width, frame_height)
        eye_data = self.eye_detector.detect(frame, face_landmark)
        left_eye = eye_data["left_eye"]
        right_eye = eye_data["right_eye"]
        left_box = [int(v) for v in eye_data["left_box"]]
        right_box = [int(v) for v in eye_data["right_box"]]

        mar = calculate_mar(face_landmark, frame_width, frame_height)

        # 4. Periocular Sunglasses & Occlusion Detection
        face_skin_lum = OcclusionDetector.sample_facial_skin_luminance(frame, face_landmark)
        occ_data = self.occlusion_detector.detect(left_eye, right_eye, face_skin_luminance=face_skin_lum)
        is_occluded = bool(occ_data["is_occluded"])

        # 5. Personalized Baseline Calibration & Dynamic Gating
        if self.calibrator is not None:
            if not is_occluded:
                self.calibrator.update(avg_ear, mar, pitch, yaw, current_time=timestamp_sec)
            ear_thresh, mar_thresh = self.calibrator.get_dynamic_thresholds(pitch=pitch)
            rel_pitch = self.calibrator.get_relative_pitch(pitch)
        else:
            ear_thresh, mar_thresh = self.ear_thresh, self.mar_thresh
            rel_pitch = pitch

        is_nodding, nod_duration = self.head_pose.detect_nod(rel_pitch, current_time=timestamp_sec)
        yawning = is_yawning(mar, threshold=mar_thresh)

        # 6. Cascaded Neural Inference / Occlusion Bypass
        if is_occluded:
            left_label, left_confidence, left_prob = "Occluded", 1.0, 0.0
            right_label, right_confidence, right_prob = "Occluded", 1.0, 0.0
            left_eye_closed = False
            right_eye_closed = False
        elif avg_ear > ear_thresh:
            left_label, left_confidence, left_prob = "Awake", 0.99, 0.01
            right_label, right_confidence, right_prob = "Awake", 0.99, 0.01
            left_eye_closed = False
            right_eye_closed = False
        else:
            (left_label, left_confidence, left_prob), (right_label, right_confidence, right_prob) = (
                self.eye_inference.predict_pair(left_eye, right_eye)
            )
            left_eye_closed = (left_label == "Sleepy")
            right_eye_closed = (right_label == "Sleepy")

        # 7. Multi-Cue Temporal State Machine
        drowsiness_result = self.drowsiness_detector.update(
            left_eye_closed=left_eye_closed,
            right_eye_closed=right_eye_closed,
            yawning=yawning,
            is_occluded=is_occluded,
            is_nodding=is_nodding,
            nod_duration=nod_duration,
            current_time=timestamp_sec,
            left_eye_prob=left_prob,
            right_eye_prob=right_prob,
        )

        payload = {
            "face_detected": True,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "status": drowsiness_result["status"],
            "trigger_reason": drowsiness_result["trigger_reason"],
            "mode": drowsiness_result["mode"],
            "is_occluded": is_occluded,
            "left_eye": {
                "label": left_label,
                "confidence": round(float(left_confidence), 4),
                "prob_sleepy": round(float(left_prob), 4),
                "closed": left_eye_closed,
                "box": left_box,
            },
            "right_eye": {
                "label": right_label,
                "confidence": round(float(right_confidence), 4),
                "prob_sleepy": round(float(right_prob), 4),
                "closed": right_eye_closed,
                "box": right_box,
            },
            "ear": {
                "left": round(float(left_ear), 4),
                "right": round(float(right_ear), 4),
                "avg": round(float(avg_ear), 4),
                "thresh": round(float(ear_thresh), 4),
            },
            "mar": {
                "value": round(float(mar), 4),
                "thresh": round(float(mar_thresh), 4),
                "is_yawning": bool(yawning),
                "duration": round(float(drowsiness_result["yawn_duration"]), 2),
            },
            "pose": {
                "pitch": round(float(pitch), 2),
                "yaw": round(float(yaw), 2),
                "roll": round(float(roll), 2),
                "rel_pitch": round(float(rel_pitch), 2),
                "is_nodding": bool(is_nodding),
                "nod_duration": round(float(nod_duration), 2),
            },
            "calibration": self._calibration_snapshot(),
            "timers": {
                "eye_closed_duration": round(float(drowsiness_result["eye_closed_duration"]), 2),
                "yawn_duration": round(float(drowsiness_result["yawn_duration"]), 2),
                "nod_duration": round(float(nod_duration), 2),
                "drowsy_duration": round(float(drowsiness_result["drowsy_duration"]), 2),
            },
        }

        if include_pose_axes:
            payload["pose_data"] = pose_data

        return payload

    def _calibration_snapshot(self):
        if self.calibrator is None:
            return {
                "enabled": False,
                "is_calibrated": False,
                "progress_pct": 0.0,
                "base_ear_thresh": round(float(self.ear_thresh), 4),
            }
        return {
            "enabled": True,
            "is_calibrated": bool(self.calibrator.is_calibrated),
            "progress_pct": round(float(self.calibrator.progress_percentage), 1),
            "base_ear_thresh": round(float(self.calibrator.base_ear_thresh), 4),
        }

    def close(self):
        """Release underlying MediaPipe FaceLandmarker resources."""
        if self.face_detector is not None:
            self.face_detector.close()
