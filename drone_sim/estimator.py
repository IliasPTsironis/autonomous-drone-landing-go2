"""The drone's own state estimate from IMU + Flow deck (no Lighthouse).

Two versions, same interface:

NaiveEstimator  - what the stock firmware assumes: the ToF measures the height
                  above a FLAT floor. Over a stair or the robot's back the
                  "height" suddenly drops, so an altitude hold climbs by the
                  obstacle height; over the moving robot the flow gives the
                  velocity relative to the robot, not to the ground.

SurfaceAwareEstimator - keeps the height above the take-off floor (z) apart
                  from the height of the surface below (surf):
                     ToF = z - surf
                  A sudden ToF change that the accelerometer cannot explain
                  (|innovation| > jump_min and > jump_sigma * sigma) is a
                  change of SURFACE, not of the drone: surf absorbs it and z
                  stays put. When the camera says the drone is above the pad,
                  the robot velocity (from the tracker) is added to the flow
                  velocity, so the drone's ground velocity stays right.
                  The same logic is in crazyflie_surface_aware (params
                  surface.jumpMin / jumpSigma / robVx / robVy).
"""
import numpy as np

from sensors import FOV, NPIX


class NaiveEstimator:
    surface_aware = False

    def __init__(self, start, alpha=0.08, beta=0.003, k_v=0.12, tof_sigma=0.01):
        self.p = np.array(start, float)     # x, y odometry; z
        self.v = np.zeros(3)
        self.alpha, self.beta, self.k_v = alpha, beta, k_v
        self.tof_sigma = tof_sigma
        self.surf = 0.0
        self.jumps = 0
        self.over_robot = False
        self.v_robot = np.zeros(2)
        self.v_rel = np.zeros(2)            # flow-only velocity w.r.t. the surface below

    def robot_hint(self, over_robot, v_robot_xy):
        self.over_robot = bool(over_robot)
        self.v_robot = np.asarray(v_robot_xy, float)

    def height_above_surface(self):
        return self.p[2] - self.surf

    def _tof_update(self, h, dt):
        r = (h + self.surf) - self.p[2]
        self.p[2] += self.alpha * r
        self.v[2] += self.beta / dt * r

    def step(self, acc, meas, R, dt):
        self.v += acc * dt
        self.p += self.v * dt
        if meas["tof"] is not None:
            self._tof_update(meas["tof"] * R[2, 2], dt)
        if meas["flow_px"] is not None:
            h = max(self.height_above_surface(), 0.05)
            v_body = meas["flow_px"] * FOV / NPIX / dt * h
            v_xy = (R[:2, :2] @ v_body)
            self.v_rel += self.k_v * (v_xy - self.v_rel)
            if self.surface_aware and self.over_robot:
                v_xy = v_xy + self.v_robot
            self.v[:2] += self.k_v * (v_xy - self.v[:2])
        return self.p.copy(), self.v.copy()


class SurfaceAwareEstimator(NaiveEstimator):
    surface_aware = True

    def __init__(self, start, jump_min=0.04, jump_sigma=5.0, confirm=2, **kw):
        super().__init__(start, **kw)
        self.jump_min, self.jump_sigma, self.confirm = jump_min, jump_sigma, confirm
        self._pending = 0

    def _tof_update(self, h, dt):
        r = (h + self.surf) - self.p[2]
        thr = max(self.jump_min, self.jump_sigma * (self.tof_sigma + 0.01 * h))
        if abs(r) > thr:
            self._pending += 1
            if self._pending >= self.confirm:      # a real step, not a single bad sample
                self.surf -= r                     # the surface moved, the drone did not
                self.jumps += 1
                self._pending = 0
            return
        self._pending = 0
        self.p[2] += self.alpha * r
        self.v[2] += self.beta / dt * r


def make_estimator(kind, start):
    return {"surface": SurfaceAwareEstimator, "naive": NaiveEstimator}[kind](start)
