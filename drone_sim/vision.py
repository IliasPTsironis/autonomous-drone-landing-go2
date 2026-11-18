"""AI-deck image -> ArUco -> pad position in the world frame."""
import cv2
import numpy as np
from sim_scene import ARUCO_DICT, MARKER_ID, MARKER_SIZE, camera_matrix

# OpenCV camera frame (x right, y down, z forward) -> MuJoCo camera frame
# (x right, y up, z backward).
CV2MJ = np.diag([1.0, -1.0, -1.0])


class PadDetector:
    def __init__(self):
        d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, params)
        self.K = camera_matrix()
        self.dist = np.zeros(5)
        s = MARKER_SIZE / 2
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)

    def detect(self, gray):
        """Returns (corners, position of the marker centre in the OpenCV camera frame)."""
        corners, ids, _ = self.det.detectMarkers(gray)
        if ids is None:
            return None, None
        for c, i in zip(corners, ids.ravel()):
            if i == MARKER_ID:
                ok, rvec, tvec = cv2.solvePnP(self.obj, c.reshape(4, 2).astype(np.float64),
                                              self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok:
                    return c, tvec.ravel()
        return None, None

    @staticmethod
    def to_world(p_cv, cam_pos, cam_R):
        """Marker position in the world, given the camera pose (as the drone believes it)."""
        return cam_pos + cam_R @ (CV2MJ @ p_cv)


def degrade(rgb, rng, noise=4.0):
    """Make the clean render look a bit more like the grey AI-deck image."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (3, 3), 0.6)
    g += rng.normal(0, noise, g.shape)
    return np.clip(g, 0, 255).astype(np.uint8)
