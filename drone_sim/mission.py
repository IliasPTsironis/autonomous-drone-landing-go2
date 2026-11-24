"""The drone's decision logic for the "pick-up" scenario.

The drone takes off from the GO2's back, flies a short task away from it
(OUTBOUND), comes back to where it took off (RETURN, by its own odometry), and
meanwhile the robot has walked away. There it turns once around itself (SCAN)
with the AI-deck camera pitched forward, finds the nested ArUco, and lands on
the moving robot. No communication with the robot, no Lighthouse.

TAKEOFF  -> climb to the cruise height
OUTBOUND -> fly to the task waypoint, hover a moment
RETURN   -> fly back to the take-off point (odometry)
SCAN     -> yaw 360 deg on the spot looking for the marker
SPIRAL   -> not seen: widen the search on an outward spiral, still yawing
APPROACH -> the neural detector saw the GO2 far away (no ArUco yet): fly
            towards its rough position, facing it, until the ArUco is read
TRACK    -> face the robot, fly to it (IMM prediction + velocity feed-forward),
            descend only while centred
BLIND    -> last centimetres: commit, following the prediction
REACQUIRE-> marker lost: climb a bit, go to the predicted position, then SCAN

All positions are in the drone's ODOMETRY frame (origin = take-off point on
the robot); the robot is measured in the same frame, so the relative geometry
used for landing is right even though the odometry drifts slowly.
"""
import numpy as np
from tracker import IMMTracker


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class LandingMission:
    def __init__(self, waypoint, cruise_h=1.0, cruise_speed=0.6, hover_time=2.0,
                 scan_h=0.7, scan_rate=0.8, spiral_pitch=1.0, spiral_speed=0.7,
                 kp=2.0, ki=0.6, lead=0.05, h_blind=0.10, align_go=0.03, align_commit=0.02,
                 align_abort=0.15, lost_timeout=0.8, reacquire_time=3.0):
        self.waypoint = np.asarray(waypoint, float)
        self.cruise_h, self.cruise_speed, self.hover_time = cruise_h, cruise_speed, hover_time
        self.scan_h = scan_h        # lower than cruise: a flat marker is read farther from low
        self.scan_rate, self.spiral_pitch, self.spiral_speed = scan_rate, spiral_pitch, spiral_speed
        self.kp, self.ki, self.lead, self.h_blind = kp, ki, lead, h_blind
        self.align_go, self.align_commit, self.align_abort = align_go, align_commit, align_abort
        self.lost_timeout, self.reacquire_time = lost_timeout, reacquire_time
        self.kf = IMMTracker()
        self.state = "TAKEOFF"
        self.t_state = 0.0
        self.t_last_meas = -1e9
        self.recent = []
        self.i_err = np.zeros(2)
        self.err_f = 1.0
        self.t_prev = None
        self.v_ff = np.zeros(2)
        self.n_lost = 0
        self.t_first_seen = None
        self.t_search_start = None
        self.scan_turned = 0.0
        self.spiral_centre = np.zeros(2)
        self.spiral_angle = 0.0
        self.yaw_rate = 0.0
        self.coarse = None            # rough robot xy from the detector (odometry frame)
        self.t_coarse = -1e9
        self.coarse_hits = []
        self.n_coarse = 0
        self.t_first_coarse = None

    def _set(self, s, t):
        self.state, self.t_state = s, t

    def _goto(self, pos, target_xy, target_z, speed):
        e = np.asarray(target_xy) - pos[:2]
        n = np.linalg.norm(e)
        v = e / n * min(speed, 1.2 * n) if n > 1e-6 else np.zeros(2)
        return np.array([v[0], v[1], np.clip(1.5 * (target_z - pos[2]), -0.4, 0.4)])

    def _start_scan(self, t):
        self.scan_turned = 0.0
        if self.t_search_start is None:
            self.t_search_start = t
        self._set("SCAN", t)

    def step(self, t, drone_pos, drone_yaw, measurements, dt, coarse=()):
        """measurements: ArUco (t, (x, y, z, yaw), sigma); coarse: detector (t, (x, y)).
        Returns (v_cmd xyz in odometry frame, yaw rate)."""
        self.yaw_rate = 0.0
        if self.state not in ("TAKEOFF", "OUTBOUND"):
            for tc, xy in coarse:
                xy = np.asarray(xy, float)
                if self.coarse is None or t - self.t_coarse > 2.0:
                    self.coarse = xy.copy()
                else:
                    self.coarse += 0.3 * (xy - self.coarse)
                self.t_coarse = tc
                self.coarse_hits = [x for x in self.coarse_hits if tc - x < 0.6] + [tc]
                self.n_coarse += 1
                if self.t_first_coarse is None:
                    self.t_first_coarse = t
        for tc, p, sig in measurements:            # p = (x, y, z, yaw) of the pad
            if self.state in ("TAKEOFF", "OUTBOUND"):
                continue                            # not looking for the robot yet
            self.kf.update(tc, p, sig)
            self.t_last_meas = tc
            self.recent = [x for x in self.recent if tc - x < 0.4] + [tc]
            if self.t_first_seen is None:
                self.t_first_seen = t

        s = self.state
        if s == "TAKEOFF":
            if drone_pos[2] > self.cruise_h - 0.1:
                self._set("OUTBOUND", t)
            return np.array([0, 0, 0.4]), 0.0

        if s == "OUTBOUND":
            if np.linalg.norm(self.waypoint - drone_pos[:2]) < 0.1:
                if t - self.t_state > self.hover_time + 0.5:
                    self._set("RETURN", t)
                return self._goto(drone_pos, self.waypoint, self.cruise_h, 0.3), 0.0
            self.t_state = t
            return self._goto(drone_pos, self.waypoint, self.cruise_h, self.cruise_speed), 0.0

        if s in ("RETURN", "SCAN", "SPIRAL", "REACQUIRE", "APPROACH") and len(self.recent) >= 2 \
                and t - self.t_last_meas < 0.3:
            self._set("TRACK", t)
            self.i_err[:] = 0.0
            s = "TRACK"
        if s in ("SCAN", "SPIRAL") and len(self.coarse_hits) >= 2 and t - self.t_coarse < 0.3:
            self._set("APPROACH", t)
            s = "APPROACH"

        if s == "APPROACH":
            if t - self.t_coarse > 2.0:                 # lost it: look around again
                self._start_scan(t)
                return np.zeros(3), 0.0
            e = self.coarse - drone_pos[:2]
            n = np.linalg.norm(e)
            self.yaw_rate = float(np.clip(1.5 * wrap(np.arctan2(e[1], e[0]) - drone_yaw), -1.0, 1.0))
            # Stop ~0.6 m short: from there the forward-pitched camera reads the ArUco.
            goal = self.coarse - e / max(n, 1e-6) * 0.6 if n > 0.6 else drone_pos[:2]
            return self._goto(drone_pos, goal, self.scan_h, 0.8), self.yaw_rate

        if s == "RETURN":
            if np.linalg.norm(drone_pos[:2]) < 0.15:
                self._start_scan(t)
                return np.zeros(3), 0.0
            return self._goto(drone_pos, np.zeros(2), self.cruise_h, self.cruise_speed), 0.0

        if s == "SCAN":
            self.scan_turned += self.scan_rate * dt
            if self.scan_turned >= 2 * np.pi:
                self.spiral_centre = drone_pos[:2].copy()
                self.spiral_angle = 0.0
                self._set("SPIRAL", t)
            self.yaw_rate = self.scan_rate if abs(drone_pos[2] - self.scan_h) < 0.1 else 0.0
            if self.yaw_rate == 0.0:
                self.scan_turned -= self.scan_rate * dt          # descend first, then turn
            return self._goto(drone_pos, drone_pos[:2], self.scan_h, 0.0), self.yaw_rate

        if s == "SPIRAL":
            r = self.spiral_pitch * self.spiral_angle / (2 * np.pi) + 0.5
            self.spiral_angle += self.spiral_speed * dt / max(r, 0.5)
            target = self.spiral_centre + r * np.array([np.cos(self.spiral_angle), np.sin(self.spiral_angle)])
            self.yaw_rate = self.scan_rate
            return self._goto(drone_pos, target, self.scan_h, self.spiral_speed + 0.2), self.yaw_rate

        if s == "REACQUIRE":
            if t - self.t_state > self.reacquire_time:
                self.kf.reset()
                self._start_scan(t)
                return np.zeros(3), 0.0
            target, _ = self.kf.predict(t)
            e = target[:2] - drone_pos[:2]
            self.yaw_rate = float(np.clip(1.5 * wrap(np.arctan2(e[1], e[0]) - drone_yaw), -1, 1)) \
                if np.linalg.norm(e) > 0.3 else 0.0
            return self._goto(drone_pos, target[:2], max(self.scan_h, target[2] + 0.5), 0.8), self.yaw_rate

        # ---- TRACK / BLIND ----
        target, v_t = self.kf.predict(t + self.lead)
        e = target[:2] - drone_pos[:2]
        dist = np.linalg.norm(e)
        dt_c = dt if self.t_prev is None else t - self.t_prev
        self.t_prev = t
        if dist < 0.3:
            self.i_err = np.clip(self.i_err + e * dt_c, -0.15 / self.ki, 0.15 / self.ki)
        self.v_ff = v_t
        v_xy = v_t + self.kp * e + self.ki * self.i_err
        h = drone_pos[2] - target[2]
        self.err_f += min(1.0, dt_c / 0.2) * (dist - self.err_f)
        err = max(dist, self.err_f)
        # Face the robot while far, so the forward-pitched camera keeps it in view.
        if dist > 0.3:
            self.yaw_rate = float(np.clip(1.5 * wrap(np.arctan2(e[1], e[0]) - drone_yaw), -1.0, 1.0))

        if s == "TRACK":
            if t - self.t_last_meas > self.lost_timeout:
                self.n_lost += 1
                self._set("REACQUIRE", t)
                return np.array([v_xy[0], v_xy[1], 0.3]), self.yaw_rate
            settled = t - self.kf.t_first > 0.6
            if h < self.h_blind and err < self.align_commit:
                self._set("BLIND", t)
                s = "BLIND"
            elif h < self.h_blind:
                vz = 0.1
            elif err < self.align_go * (1.0 + 0.7 * np.clip((h - 0.3) / 0.3, 0, 1)) and settled:
                vz = -0.3 if h > 0.45 else -0.2
            elif err > self.align_abort:
                vz = float(np.clip(1.5 * (target[2] + 0.5 - drone_pos[2]), -0.3, 0.3))
            else:
                vz = 0.0
            if s == "TRACK":
                return np.array([v_xy[0], v_xy[1], vz]), self.yaw_rate

        if err > 0.06:
            self._set("TRACK", t)
            return np.array([v_xy[0], v_xy[1], 0.4]), self.yaw_rate
        return np.array([v_xy[0], v_xy[1], -0.4]), self.yaw_rate
