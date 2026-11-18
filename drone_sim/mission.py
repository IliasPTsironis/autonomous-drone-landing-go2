"""The drone's decision logic (state machine) and controllers.

TAKEOFF  -> climb to the search height
SEARCH   -> sweep the arena in lanes ("lawnmower") until the ArUco is seen
TRACK    -> follow the robot: aim where it WILL be (Kalman prediction),
            match its velocity, descend only while well aligned
BLIND    -> last ~20 cm: the marker no longer fits in the image, keep
            following the prediction and touch down
REACQUIRE-> marker lost: climb and fly to the predicted position, if still
            nothing go back to SEARCH around that point
"""
import numpy as np
from kalman import ConstantVelocityKF


class LandingMission:
    def __init__(self, arena=5.0, search_h=1.1, search_speed=0.6, lane=0.8,
                 kp=2.0, ki=0.6, lead=0.05, h_blind=0.16, align_go=0.03, align_abort=0.15,
                 lost_timeout=0.8, reacquire_time=3.0):
        self.half = arena / 2 - 0.3
        self.search_h, self.search_speed, self.lane = search_h, search_speed, lane
        self.kp, self.ki, self.lead, self.h_blind = kp, ki, lead, h_blind
        self.i_err = np.zeros(2)     # integral of the xy error (removes steady offsets)
        self.err_f = 1.0             # low-pass filtered xy error
        self.t_prev = None
        self.align_go, self.align_abort = align_go, align_abort
        self.lost_timeout, self.reacquire_time = lost_timeout, reacquire_time
        self.kf = ConstantVelocityKF()
        self.state = "TAKEOFF"
        self.t_state = 0.0
        self.t_last_meas = -1e9
        self.recent = []            # capture times of recent detections
        self.waypoints = []
        self.wp_i = 0
        self.n_lost = 0
        self.t_first_seen = None

    # ---------- helpers ----------
    def _set(self, s, t):
        self.state, self.t_state = s, t

    def _lawnmower(self, start_xy, vertical=False):
        """Lanes across the arena, starting from the side closest to start_xy.
        Lane spacing < camera footprint so that nothing is skipped."""
        h = self.half
        n = int(np.ceil(2 * h / self.lane)) + 1
        lanes = np.linspace(-h, h, n)
        a = 1 if vertical else 0          # coordinate that changes between lanes
        if start_xy[a] > 0:
            lanes = lanes[::-1]
        wps, forward = [], start_xy[1 - a] < 0
        for c in lanes:
            ends = (-h, h) if forward else (h, -h)
            for e in ends:
                p = np.zeros(2); p[a] = c; p[1 - a] = e
                wps.append(p)
            forward = not forward
        return wps

    def _goto(self, pos, target_xy, target_z, speed):
        e = np.asarray(target_xy) - pos[:2]
        n = np.linalg.norm(e)
        v = e / n * min(speed, 1.2 * n) if n > 1e-6 else np.zeros(2)
        return np.array([v[0], v[1], np.clip(1.5 * (target_z - pos[2]), -0.4, 0.4)])

    # ---------- main ----------
    def step(self, t, drone_pos, measurements):
        """drone_pos: drone's own position estimate; measurements: list of
        (t_capture, pad_xyz_world, sigma) that arrived since the last call."""
        for tc, p, sig in measurements:
            self.kf.update(tc, p, sig)
            self.t_last_meas = tc
            self.recent = [x for x in self.recent if tc - x < 0.4] + [tc]
            if self.t_first_seen is None:
                self.t_first_seen = t

        s = self.state
        if s == "TAKEOFF":
            if drone_pos[2] > self.search_h - 0.1:
                self.waypoints, self.wp_i = self._lawnmower(drone_pos[:2]), 0
                self.sweeps = 0
                self._set("SEARCH", t)
            return np.array([0, 0, 0.4])

        if s in ("SEARCH", "REACQUIRE") and len(self.recent) >= 2 and t - self.t_last_meas < 0.3:
            self._set("TRACK", t)
            s = "TRACK"

        if s == "SEARCH":
            wp = self.waypoints[self.wp_i]
            if np.linalg.norm(wp - drone_pos[:2]) < 0.1:
                self.wp_i += 1
                if self.wp_i >= len(self.waypoints):     # arena covered: sweep the other way
                    self.sweeps += 1
                    self.waypoints = self._lawnmower(drone_pos[:2], vertical=self.sweeps % 2 == 1)
                    self.wp_i = 0
            return self._goto(drone_pos, self.waypoints[self.wp_i], self.search_h, self.search_speed)

        if s == "REACQUIRE":
            if t - self.t_state > self.reacquire_time:
                self.waypoints, self.wp_i = self._lawnmower(drone_pos[:2]), 0
                self.kf.reset()
                self._set("SEARCH", t)
                return np.zeros(3)
            target, _ = self.kf.predict(t)
            return self._goto(drone_pos, target[:2], self.search_h, 0.8)

        # ---- TRACK / BLIND: follow the predicted robot position ----
        # Position error to the robot "now" (the prediction already covers the
        # camera latency), plus the robot velocity as feed-forward so that the
        # drone moves WITH the robot instead of chasing it.
        target, v_t = self.kf.predict(t + self.lead)
        e = target[:2] - drone_pos[:2]
        dt = 0.01 if self.t_prev is None else t - self.t_prev
        self.t_prev = t
        self.i_err = np.clip(self.i_err + e * dt, -0.15 / self.ki, 0.15 / self.ki)
        v_xy = v_t + self.kp * e + self.ki * self.i_err     # feed-forward + PI
        h = drone_pos[2] - target[2]          # height above the pad
        err_now = np.linalg.norm(e)
        self.err_f += min(1.0, dt / 0.2) * (err_now - self.err_f)
        err = max(err_now, self.err_f)

        if s == "TRACK":
            if t - self.t_last_meas > self.lost_timeout:
                self.n_lost += 1
                self._set("REACQUIRE", t)
                return np.array([v_xy[0], v_xy[1], 0.3])
            settled = t - self.kf.t_first > 0.6
            if h < self.h_blind and err < self.align_go:
                self._set("BLIND", t)
                s = "BLIND"
            elif err < 1.7 * self.align_go and settled:
                vz = -0.3 if h > 0.45 else -0.25
            elif err > self.align_abort:
                vz = 0.3 if h < 0.9 else 0.0
            else:
                vz = 0.0
            if s == "TRACK":
                return np.array([v_xy[0], v_xy[1], vz])

        # BLIND: commit to the landing following the prediction.
        if s == "BLIND" and err_now > 0.06:           # clearly off: abort and climb
            self._set("TRACK", t)
            return np.array([v_xy[0], v_xy[1], 0.4])
        return np.array([v_xy[0], v_xy[1], -0.4])
