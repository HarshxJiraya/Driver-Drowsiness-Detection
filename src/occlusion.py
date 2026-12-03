from collections import deque
import cv2
import numpy as np


class OcclusionDetector:
    """
    Periocular Occlusion & Sunglasses Detector.
    
    Detects whether the driver is wearing dark sunglasses or tinted driving lenses
    by analyzing periocular grayscale luminance, spatial variance, and dark pixel distribution.
    Debounces decisions across a temporal sliding window to avoid transient flicker.
    """

    def __init__(
        self,
        history_size=10,
        sunglasses_vote_thresh=0.6,
        mean_dark_thresh=65.0,
        variance_thresh=20.0,
        dark_pixel_ratio_thresh=0.45,
    ):
        """
        Parameters
        ----------
        history_size : int
            Number of consecutive frames in the temporal voting window.
        sunglasses_vote_thresh : float
            Fraction of frames in window that must vote occluded to confirm sunglasses.
        mean_dark_thresh : float
            Grayscale intensity mean below which lens is considered dark tinted.
        variance_thresh : float
            Texture standard deviation below which lens is considered uniform dark glass.
        dark_pixel_ratio_thresh : float
            Fraction of pixels with luminance < 50 required to trigger dark lens flag.
        """
        self.history_size = history_size
        self.sunglasses_vote_thresh = sunglasses_vote_thresh
        self.mean_dark_thresh = mean_dark_thresh
        self.variance_thresh = variance_thresh
        self.dark_pixel_ratio_thresh = dark_pixel_ratio_thresh

        # Temporal rolling window for stability
        self.history = deque(maxlen=history_size)
        self.last_confidence = 0.0
        self.is_occluded = False

    def _analyze_eye_crop(self, eye_crop):
        """
        Compute photometric occlusion score for a single eye crop.
        Returns a score in [0.0, 1.0] where 1.0 = definitely occluded by dark lens.
        """
        if eye_crop is None or eye_crop.size == 0:
            return 1.0

        if len(eye_crop.shape) == 3:
            gray = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_crop

        mean_val = float(np.mean(gray))
        std_val = float(np.std(gray))
        dark_ratio = float(np.count_nonzero(gray < 50)) / float(gray.size)

        # 1. Dark tint score (lower mean = higher score)
        tint_score = max(0.0, min(1.0, (self.mean_dark_thresh - mean_val) / 35.0))

        # 2. Uniformity score (natural open eyes have high variance between sclera and pupil ~25-50;
        # dark sunglasses have very low spatial variance < 18)
        uniformity_score = max(0.0, min(1.0, (self.variance_thresh - std_val) / 15.0))

        # 3. Dark saturation ratio score
        dark_score = max(0.0, min(1.0, (dark_ratio - 0.25) / (self.dark_pixel_ratio_thresh - 0.25)))

        # Weighted combination: heavily dark + uniform texture = sunglasses lens
        combined_score = 0.40 * tint_score + 0.35 * uniformity_score + 0.25 * dark_score
        return float(np.clip(combined_score, 0.0, 1.0))

    def detect(self, left_eye_crop, right_eye_crop):
        """
        Evaluate bilateral eye crops for sunglasses or dark lens occlusion.

        Parameters
        ----------
        left_eye_crop : numpy.ndarray
            Cropped left eye region.
        right_eye_crop : numpy.ndarray
            Cropped right eye region.

        Returns
        -------
        dict
            {
                "is_occluded": bool,
                "confidence": float,
                "status": str,  # "Clear" or "Sunglasses Detected"
                "left_score": float,
                "right_score": float
            }
        """
        left_score = self._analyze_eye_crop(left_eye_crop)
        right_score = self._analyze_eye_crop(right_eye_crop)

        # Bilateral consistency: Sunglasses occlude both eyes simultaneously
        bilateral_score = (left_score + right_score) / 2.0
        frame_vote = (bilateral_score >= 0.50) and (left_score >= 0.40) and (right_score >= 0.40)

        self.history.append(frame_vote)

        # Debounced temporal voting
        if len(self.history) > 0:
            vote_fraction = sum(self.history) / len(self.history)
        else:
            vote_fraction = 0.0

        self.is_occluded = vote_fraction >= self.sunglasses_vote_thresh
        self.last_confidence = float(vote_fraction)

        status = "Sunglasses Detected" if self.is_occluded else "Clear"

        return {
            "is_occluded": self.is_occluded,
            "confidence": self.last_confidence,
            "status": status,
            "left_score": left_score,
            "right_score": right_score,
        }
