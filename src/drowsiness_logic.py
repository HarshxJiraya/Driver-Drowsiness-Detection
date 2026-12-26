import time


class DrowsinessDetector:
    """
    Multi-Cue Context-Aware Temporal Drowsiness State Machine.

    Supports two operating modes:
    1. Normal Vision Mode: Fuses bilateral eye closure, prolonged yawning, and 3D head nodding.
    2. Occlusion Fallback Mode: Active when sunglasses or tinted driving lenses are detected.
       Bypasses unreliable ocular inputs and enforces secondary monitoring via head nodding
       dynamics (microsleep indicator) and mouth aspect ratio (yawning frequency/duration).
    """

    def __init__(
        self,
        eye_closed_threshold=2.0,
        yawning_threshold=3.0,
        nod_threshold=1.2,
        drowsiness_duration=1.5,
        glitch_grace_s=0.20,
    ):
        """
        Parameters
        ----------
        eye_closed_threshold : float
            Consecutive seconds of bilateral eye closure before trigger.
        yawning_threshold : float
            Consecutive seconds of wide mouth opening before yawn trigger.
        nod_threshold : float
            Consecutive seconds of downward head nodding before trigger.
        drowsiness_duration : float
            Persistence duration in seconds required to declare "Drowsy".
        glitch_grace_s : float
            Transient miss tolerance in seconds before resetting active closure/drowsy timers.
        """
        self.eye_closed_threshold = eye_closed_threshold
        self.yawning_threshold = yawning_threshold
        self.nod_threshold = nod_threshold
        self.drowsiness_duration = drowsiness_duration
        self.glitch_grace_s = glitch_grace_s

        # Timers
        self.eye_close_start = None
        self.last_eye_closed_time = None
        self.yawning_start = None
        self.nod_start = None
        self.drowsy_start = None
        self.last_drowsy_signal_time = None

        # Tracking state
        self.last_trigger_reason = "Normal"

    def update(
        self,
        left_eye_closed,
        right_eye_closed,
        yawning,
        is_occluded=False,
        is_nodding=False,
        nod_duration=0.0,
        current_time=None,
        left_eye_prob=None,
        right_eye_prob=None,
    ):
        """
        Evaluate temporal cues and update driver fatigue state.

        Parameters
        ----------
        left_eye_closed : bool
            True if left eye is classified sleepy/closed.
        right_eye_closed : bool
            True if right eye is classified sleepy/closed.
        yawning : bool
            True if mouth aspect ratio indicates yawning.
        is_occluded : bool, optional
            True if eyes are occluded by sunglasses.
        is_nodding : bool, optional
            True if 3D head pose indicates downward head nodding.
        nod_duration : float, optional
            Elapsed seconds of continuous head nodding.
        current_time : float, optional
            Current timestamp in seconds.

        Returns
        -------
        dict
            Comprehensive state and diagnostic telemetry dictionary.
        """
        if current_time is None:
            current_time = time.time()

        # -------------------------------------------------------------
        # 1. Primary Cue: Bilateral Eye Closure (Disabled when occluded)
        # -------------------------------------------------------------
        if left_eye_prob is not None and right_eye_prob is not None:
            both_eye_closed = (
                ((float(left_eye_prob) + float(right_eye_prob)) / 2.0 >= 0.50)
                and (min(float(left_eye_prob), float(right_eye_prob)) >= 0.25)
            )
        else:
            both_eye_closed = left_eye_closed and right_eye_closed

        if is_occluded:
            # When sunglasses are worn, ocular closure is physically unobservable
            self.eye_close_start = None
            self.last_eye_closed_time = None
            eye_closed_duration = 0.0
            prolonged_eye_closed = False
            both_eye_closed = False
        else:
            if both_eye_closed:
                if self.eye_close_start is None:
                    self.eye_close_start = current_time
                self.last_eye_closed_time = current_time
                eye_closed_duration = current_time - self.eye_close_start
            else:
                if (
                    self.eye_close_start is not None
                    and self.last_eye_closed_time is not None
                    and (current_time - self.last_eye_closed_time) < self.glitch_grace_s
                ):
                    eye_closed_duration = current_time - self.eye_close_start
                else:
                    self.eye_close_start = None
                    self.last_eye_closed_time = None
                    eye_closed_duration = 0.0

            prolonged_eye_closed = eye_closed_duration > self.eye_closed_threshold

        # -------------------------------------------------------------
        # 2. Oral Cue: Yawning Duration (Always Observable)
        # -------------------------------------------------------------
        if yawning:
            if self.yawning_start is None:
                self.yawning_start = current_time
            yawn_duration = current_time - self.yawning_start
        else:
            self.yawning_start = None
            yawn_duration = 0.0

        prolonged_yawning = yawn_duration > self.yawning_threshold

        # -------------------------------------------------------------
        # 3. 3D Head Pose Cue: Head Nodding Dynamics (Microsleep)
        # -------------------------------------------------------------
        prolonged_nodding = nod_duration > self.nod_threshold

        # -------------------------------------------------------------
        # 4. Multi-Modal Decision Logic & Reason Identification
        # -------------------------------------------------------------
        active_reasons = []

        if is_occluded:
            # Occlusion Fallback Mode: Rely on head nodding & yawning
            mode = "OCCLUDED_FALLBACK"

            if prolonged_nodding:
                active_reasons.append("Head Nodding (Microsleep)")
            if prolonged_yawning:
                active_reasons.append("Prolonged Yawning")
            # Compound cue: subtle head droop co-occurring with yawning
            if nod_duration > 0.6 and yawn_duration > 1.0:
                active_reasons.append("Compound Head-Droop & Yawn")

            drowsiness_signal = len(active_reasons) > 0
        else:
            # Full Vision Mode: All cues available
            mode = "FULL_VISION"

            if prolonged_eye_closed:
                active_reasons.append("Prolonged Eye Closure")
            if prolonged_yawning:
                active_reasons.append("Prolonged Yawning")
            if prolonged_nodding:
                active_reasons.append("Head Nodding")

            drowsiness_signal = len(active_reasons) > 0

        # -------------------------------------------------------------
        # 5. Temporal Confirmation Filter
        # -------------------------------------------------------------
        if drowsiness_signal:
            if self.drowsy_start is None:
                self.drowsy_start = current_time
            self.last_drowsy_signal_time = current_time
            drowsiness_elapsed = current_time - self.drowsy_start
            self.last_trigger_reason = " + ".join(active_reasons)
        else:
            if (
                self.drowsy_start is not None
                and self.last_drowsy_signal_time is not None
                and (current_time - self.last_drowsy_signal_time) < self.glitch_grace_s
            ):
                drowsiness_elapsed = current_time - self.drowsy_start
            else:
                self.drowsy_start = None
                self.last_drowsy_signal_time = None
                drowsiness_elapsed = 0.0
                self.last_trigger_reason = "Alert"

        is_drowsy = drowsiness_elapsed > self.drowsiness_duration
        status = "Drowsy" if is_drowsy else "Awake"

        return {
            "status": status,
            "mode": mode,
            "is_occluded": is_occluded,
            "both_eyes_closed": both_eye_closed,
            "prolonged_eye_closure": prolonged_eye_closed,
            "confirmed_yawn": prolonged_yawning,
            "prolonged_nodding": prolonged_nodding,
            "eye_closed_duration": eye_closed_duration,
            "yawn_duration": yawn_duration,
            "nod_duration": nod_duration,
            "drowsy_duration": drowsiness_elapsed,
            "trigger_reason": self.last_trigger_reason,
        }
