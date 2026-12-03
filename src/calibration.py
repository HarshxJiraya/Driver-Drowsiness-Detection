import time
import numpy as np


class CalibrationManager:
    """
    Personalized Baseline Self-Calibrator and Dynamic Threshold Generator.
    
    Collects clean ocular (EAR) and oral (MAR) baseline statistics during an initial
    calibration window (default: 5.0 seconds) while the driver is alert.
    Dynamically adjusts detection thresholds based on real-time 3D head pitch
    to compensate for camera perspective distortions (e.g., downward head tilt).
    """

    def __init__(
        self,
        calibration_duration=5.0,
        min_samples=30,
        default_ear_thresh=0.28,
        default_mar_thresh=0.60,
        pitch_compensation_factor=0.25,
        max_pitch_deg=18.0,
        max_yaw_deg=45.0,
        verbose=True,
    ):
        """
        Parameters
        ----------
        calibration_duration : float
            Calibration window in seconds.
        min_samples : int
            Minimum valid facial samples required to finalize baseline.
        default_ear_thresh : float
            Fallback EAR threshold before calibration completes.
        default_mar_thresh : float
            Fallback MAR threshold before calibration completes.
        pitch_compensation_factor : float
            Scaling factor to reduce EAR threshold during downward head pitch.
        max_pitch_deg : float
            Maximum absolute pitch angle accepted during baseline calibration.
        max_yaw_deg : float
            Maximum absolute yaw angle accepted during calibration (supports off-axis mounts).
        verbose : bool
            Whether to print calibration completion summary to stdout.
        """
        self.calibration_duration = calibration_duration
        self.min_samples = min_samples
        self.default_ear_thresh = default_ear_thresh
        self.default_mar_thresh = default_mar_thresh
        self.pitch_compensation_factor = pitch_compensation_factor
        self.max_pitch_deg = max_pitch_deg
        self.max_yaw_deg = max_yaw_deg
        self.verbose = verbose

        # State tracking
        self.start_time = None
        self.last_time = None
        self.is_calibrated = False
        self.ear_samples = []
        self.mar_samples = []

        # Baseline statistics
        self.mean_ear = default_ear_thresh
        self.std_ear = 0.03
        self.mean_mar = 0.20
        self.base_ear_thresh = default_ear_thresh
        self.base_mar_thresh = default_mar_thresh

    def update(self, ear, mar, pitch, yaw, current_time=None):
        """
        Feed current frame metrics into the calibrator.

        Parameters
        ----------
        ear : float
            Bilateral average Eye Aspect Ratio.
        mar : float
            Mouth Aspect Ratio.
        pitch : float
            Head pitch in degrees.
        yaw : float
            Head yaw in degrees.
        current_time : float, optional
            Timestamp in seconds.
        """
        if self.is_calibrated:
            return

        if current_time is None:
            current_time = time.time()

        if self.start_time is None:
            self.start_time = current_time
        self.last_time = current_time

        elapsed = current_time - self.start_time

        # Filter out noisy frames during calibration:
        # Only accept samples when driver is not looking sharply away, yawning, or blinking
        head_is_neutral = (abs(pitch) < self.max_pitch_deg) and (abs(yaw) < self.max_yaw_deg)
        mouth_is_closed = mar < 0.45
        eyes_not_closed = ear > 0.18

        if head_is_neutral and mouth_is_closed and eyes_not_closed:
            self.ear_samples.append(ear)
            self.mar_samples.append(mar)

        # Check if calibration window has elapsed with sufficient samples
        if elapsed >= self.calibration_duration and len(self.ear_samples) >= self.min_samples:
            self._finalize_calibration()

    def _finalize_calibration(self):
        """Compute personalized baseline statistics and set dynamic base thresholds."""
        ear_arr = np.array(self.ear_samples)
        mar_arr = np.array(self.mar_samples)

        self.mean_ear = float(np.mean(ear_arr))
        self.std_ear = float(np.std(ear_arr))
        self.mean_mar = float(np.mean(mar_arr))

        # Personalized EAR threshold: ~1.8 standard deviations below resting open-eye mean
        # Clamped within safe biological limits [0.20, 0.35]
        calculated_ear_thresh = self.mean_ear - 1.8 * self.std_ear
        self.base_ear_thresh = float(np.clip(calculated_ear_thresh, 0.20, 0.35))

        # Personalized MAR threshold: mouth resting mean + wide open delta
        calculated_mar_thresh = max(0.55, self.mean_mar + 0.35)
        self.base_mar_thresh = float(np.clip(calculated_mar_thresh, 0.55, 0.75))

        self.is_calibrated = True
        if self.verbose:
            print(
                f"[OK] Driver Calibration Complete!\n"
                f"    Resting EAR: {self.mean_ear:.3f} (+/-{self.std_ear:.3f}) -> Dynamic Threshold: {self.base_ear_thresh:.3f}\n"
                f"    Resting MAR: {self.mean_mar:.3f} -> Yawn Threshold: {self.base_mar_thresh:.3f}\n"
                f"    Samples Accepted: {len(self.ear_samples)}"
            )

    def get_dynamic_thresholds(self, pitch=0.0):
        """
        Calculate pose-compensated dynamic EAR and MAR thresholds for the current frame.

        Parameters
        ----------
        pitch : float
            Current head pitch angle in degrees (negative = looking down).

        Returns
        -------
        tuple : (dynamic_ear_thresh: float, dynamic_mar_thresh: float)
        """
        if not self.is_calibrated:
            return self.default_ear_thresh, self.default_mar_thresh

        # Downward pitch compensation:
        # Looking down naturally narrows the perceived 2D eye height on camera.
        # Scale down the threshold smoothly if pitch < 0.
        if pitch < 0.0:
            clamped_pitch = max(-45.0, pitch)
            # Scaling fraction between 1.0 (at 0 deg) and 0.75 (at -45 deg)
            compensation = 1.0 - self.pitch_compensation_factor * (abs(clamped_pitch) / 45.0)
            dynamic_ear = self.base_ear_thresh * compensation
        else:
            dynamic_ear = self.base_ear_thresh

        dynamic_ear = float(np.clip(dynamic_ear, 0.18, 0.35))
        return dynamic_ear, self.base_mar_thresh

    @property
    def progress_percentage(self):
        """Return calibration progress from 0.0 to 100.0%."""
        if self.is_calibrated:
            return 100.0
        if self.start_time is None:
            return 0.0
        ref_time = self.last_time if self.last_time is not None else time.time()
        elapsed = ref_time - self.start_time
        return float(min(100.0, (elapsed / self.calibration_duration) * 100.0))
