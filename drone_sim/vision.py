"""AI-deck image -> nested ArUco -> pad position and yaw relative to the camera.

The pad carries a big marker (far away) with a small one in its centre (last
centimetres). OpenCV rejects the big marker while the small one is visible
inside it, so detection runs twice: after the first pass the small marker is
painted black (it sits on black cells of the big one) and the big one is
looked for again. Both give the SAME point: the pad centre.
"""
import cv2
import numpy as np
from sim_scene import ARUCO_DICT, MARKERS, SMALL_ID, SMALL_MARGIN, SMALL_SIZE, camera_matrix

# OpenCV camera frame (x right, y down, z forward) -> MuJoCo camera frame.
CV2MJ = np.diag([1.0, -1.0, -1.0])


class PadDetector:
    def __init__(self):
        d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, params)
        self.K = camera_matrix()
        self.dist = np.zeros(5)

    @staticmethod
    def _obj(size):
        s = size / 2
        return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)

    def _pose(self, c, size):
        ok, rvec, tvec = cv2.solvePnP(self._obj(size), c.reshape(4, 2).astype(np.float64),
                                      self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        return (tvec.ravel(), cv2.Rodrigues(rvec)[0]) if ok else None

    def detect(self, gray):
        out = self._detect(gray)
        if out[0] is None:
            out = self._detect_painted(gray)
        if out[0] is None:
            # Far away the small marker blurs into the big one's central cells;
            # a 2x upscale separates them again.
            big = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            c, _, _, which = self._detect(big)
            if c is not None:
                c = (c + 0.5) / 2.0 - 0.5
                mid = max(MARKERS, key=MARKERS.get) if which == "big" else SMALL_ID
                pose = self._pose(c, MARKERS[mid])
                if pose is not None:
                    return c, pose[0], pose[1], which
        return out

    def _detect_painted(self, gray):
        """Small marker too blurred to read: it still spoils the big marker's
        central cells. Paint the centre of the largest rejected candidates
        black and try again."""
        _, _, rej = self.det.detectMarkers(gray)
        k = (SMALL_SIZE + 2 * SMALL_MARGIN) / MARKERS[max(MARKERS, key=MARKERS.get)] * 1.15
        for r in sorted(rej, key=lambda r: -cv2.contourArea(r.reshape(4, 2)))[:3]:
            q = r.reshape(4, 2)
            if cv2.contourArea(q) < 150:
                break
            cen = q.mean(0)
            img = gray.copy()
            cv2.fillConvexPoly(img, (cen + k * (q - cen)).astype(np.int32), 0)
            out = self._detect(img)
            if out[0] is not None:
                return out
        return None, None, None, None

    def _detect(self, gray):
        """Returns (corners, marker centre in the OpenCV camera frame, rotation, which)
        with which = "small" / "big", or (None, None, None, None)."""
        found = {}
        corners, ids, _ = self.det.detectMarkers(gray)
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                if int(i) in MARKERS:
                    found[int(i)] = c
        if SMALL_ID in found and len(found) == 1:
            q = found[SMALL_ID].reshape(4, 2)
            cen = q.mean(0)
            k = (SMALL_SIZE + 2 * SMALL_MARGIN) / SMALL_SIZE + 0.15
            img = gray.copy()
            cv2.fillConvexPoly(img, (cen + k * (q - cen)).astype(np.int32), 0)
            corners, ids, _ = self.det.detectMarkers(img)
            if ids is not None:
                for c, i in zip(corners, ids.ravel()):
                    if int(i) in MARKERS and int(i) != SMALL_ID:
                        found[int(i)] = c
        # Prefer the big marker while it is fully visible (more pixels, better
        # yaw); use the small one when the big one no longer fits in the image.
        for mid, which in ((max(MARKERS, key=MARKERS.get), "big"), (SMALL_ID, "small")):
            if mid in found:
                pose = self._pose(found[mid], MARKERS[mid])
                if pose is not None:
                    return found[mid], pose[0], pose[1], which
        return None, None, None, None

    @staticmethod
    def to_frame(p_cv, R_cv, cam_pos, cam_R):
        p = cam_pos + cam_R @ (CV2MJ @ p_cv)
        x_axis = cam_R @ (CV2MJ @ R_cv[:, 0])
        return p, float(np.arctan2(x_axis[1], x_axis[0]))


def degrade(rgb, rng, noise=4.0):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (3, 3), 0.6)
    g += rng.normal(0, noise, g.shape)
    return np.clip(g, 0, 255).astype(np.uint8)
