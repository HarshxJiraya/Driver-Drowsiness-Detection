import cv2
import numpy as np


class HeadPoseEstimator:
    """
    3D Head Pose Estimator and Nodding Dynamics Tracker.
    
    Uses Perspective-n-Point (solvePnP) with 6 canonical facial landmarks
    from MediaPipe's 478 3D face mesh to compute Pitch, Yaw, and Roll Euler angles.
    Also tracks head-nodding dynamics (downward head droop + recovery reflex)
    typical of driver microsleep episodes.
    """

    # 3D Anthropometric model landmark indices in MediaPipe Face Mesh:
    # 1: Nose tip
    # 152: Chin
    # 33: Left eye outer corner (viewer's left)
    # 263: Right eye outer corner (viewer's right)
    # 61: Left mouth corner (viewer's left)
    # 291: Right mouth corner (viewer's right)
    LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]

    # Standard 3D metric facial model coordinates (in mm)
    # Coordinate system: X right, Y down, Z forward
    MODEL_POINTS_3D = np.array([
        [0.0, 0.0, 0.0],          # Nose tip (landmark 1)
        [0.0, 330.0, -65.0],      # Chin (landmark 152)
        [-225.0, -170.0, -135.0], # Left eye outer corner (landmark 33)
        [225.0, -170.0, -135.0],  # Right eye outer corner (landmark 263)
        [-150.0, 150.0, -125.0],  # Left mouth corner (landmark 61)
        [150.0, 150.0, -125.0],   # Right mouth corner (landmark 291)
    ], dtype=np.float64)

    def __init__(self, nod_pitch_thresh=-12.0, nod_duration_thresh=1.2):
        """
        Parameters
        ----------
        nod_pitch_thresh : float
            Pitch angle in degrees below which head is considered tilted down (nodding).
        nod_duration_thresh : float
            Consecutive seconds of downward pitch required to confirm head-nodding.
        """
        self.nod_pitch_thresh = nod_pitch_thresh
        self.nod_duration_thresh = nod_duration_thresh

        # Nod tracking state
        self.nod_start_time = None
        self.last_pitch = 0.0

    def estimate_pose(self, face_landmarks, frame_width, frame_height):
        """
        Compute 3D head rotation angles (Pitch, Yaw, Roll) in degrees.

        Parameters
        ----------
        face_landmarks : list
            MediaPipe face landmark list containing 478 points.
        frame_width : int
            Video frame width in pixels.
        frame_height : int
            Video frame height in pixels.

        Returns
        -------
        dict
            Contains pitch, yaw, roll (degrees), rvec, tvec, and 2D nose projection point.
        """
        # Extract 2D image coordinates for the 6 key landmarks
        image_points = []
        for idx in self.LANDMARK_INDICES:
            lm = face_landmarks[idx]
            x = lm.x * frame_width
            y = lm.y * frame_height
            image_points.append([x, y])
        image_points = np.array(image_points, dtype=np.float64)

        # Approximate camera intrinsic matrix (pinhole model assumption)
        focal_length = float(frame_width)
        center = (frame_width / 2.0, frame_height / 2.0)
        camera_matrix = np.array([
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # Zero distortion coefficients
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Solve Perspective-n-Point
        success, rvec, tvec = cv2.solvePnP(
            self.MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return {
                "pitch": 0.0,
                "yaw": 0.0,
                "roll": 0.0,
                "rvec": None,
                "tvec": None,
                "camera_matrix": camera_matrix,
                "nose_point": (int(image_points[0][0]), int(image_points[0][1]))
            }

        # Convert rotation vector to 3x3 rotation matrix
        rmat, _ = cv2.Rodrigues(rvec)

        # Decompose rotation matrix into Euler angles using RQ decomposition
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        # RQDecomp3x3 returns angles in degrees:
        # pitch: rotation around X axis (nodding up/down)
        # yaw: rotation around Y axis (turning left/right)
        # roll: rotation around Z axis (tilting head sideways)
        pitch_deg = float(angles[0])
        yaw_deg = float(angles[1])
        roll_deg = float(angles[2])

        self.last_pitch = pitch_deg

        return {
            "pitch": pitch_deg,
            "yaw": yaw_deg,
            "roll": roll_deg,
            "rvec": rvec,
            "tvec": tvec,
            "camera_matrix": camera_matrix,
            "nose_point": (int(image_points[0][0]), int(image_points[0][1]))
        }

    def detect_nod(self, pitch_deg, current_time):
        """
        Evaluate whether the driver is experiencing a head-nodding episode.

        Parameters
        ----------
        pitch_deg : float
            Current pitch angle in degrees (negative = tilted downwards).
        current_time : float
            Current timestamp in seconds.

        Returns
        -------
        tuple : (is_nodding: bool, nod_duration: float)
        """
        # Head tilted downwards beyond threshold
        if pitch_deg < self.nod_pitch_thresh:
            if self.nod_start_time is None:
                self.nod_start_time = current_time
            nod_duration = current_time - self.nod_start_time
        else:
            self.nod_start_time = None
            nod_duration = 0.0

        is_nodding = nod_duration >= self.nod_duration_thresh
        return is_nodding, nod_duration

    def draw_axes(self, frame, pose_data, axis_length=60):
        """
        Draw 3D coordinate axes protruding from the driver's nose tip.
        X (Red) = Pitch/Right, Y (Green) = Yaw/Down, Z (Blue) = Roll/Forward.
        """
        rvec = pose_data.get("rvec")
        tvec = pose_data.get("tvec")
        camera_matrix = pose_data.get("camera_matrix")
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        if rvec is None or tvec is None or camera_matrix is None:
            return frame

        axis_points_3D = np.array([
            [0.0, 0.0, 0.0],
            [axis_length, 0.0, 0.0],
            [0.0, axis_length, 0.0],
            [0.0, 0.0, -axis_length],
        ], dtype=np.float64)

        projected, _ = cv2.projectPoints(axis_points_3D, rvec, tvec, camera_matrix, dist_coeffs)
        p0 = tuple(projected[0].ravel().astype(int))
        p_x = tuple(projected[1].ravel().astype(int))
        p_y = tuple(projected[2].ravel().astype(int))
        p_z = tuple(projected[3].ravel().astype(int))

        cv2.line(frame, p0, p_x, (0, 0, 255), 2)  # X-axis (Red)
        cv2.line(frame, p0, p_y, (0, 255, 0), 2)  # Y-axis (Green)
        cv2.line(frame, p0, p_z, (255, 0, 0), 2)  # Z-axis (Blue)
        return frame
