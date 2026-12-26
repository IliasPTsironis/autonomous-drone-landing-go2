"""The drone's decision logic (scenario of 25/11/2026).

The drone takes off from the GO2's back and flies around freely (FREE) for a
random time while the robot walks its route of checkpoints over the stairs.
Then, from wherever it is, it climbs to the scan height (2.3 m above the
floor), turns around itself (SCAN) with the AI-deck camera pitched forward,
finds the GO2 with the neural detector, approaches while descending, and lands
on the moving robot with the nested ArUco. No communication with the robot,
no Lighthouse.

TAKEOFF  -> climb to the cruise height
FREE     -> fly to random points for a random time (the "task")
SCAN     -> climb to the scan height, then yaw 360 deg on the spot; if the
            robot is not seen, keep turning (it will come into view when it
            changes checkpoint)
APPROACH -> the neural detector sees the GO2 (no ArUco yet): fly towards it,
            facing it, descending with the distance, until the ArUco is read
TRACK    -> face the robot, fly to it (IMM prediction + velocity feed-forward),
            descend only while centred
BLIND    -> last centimetres: commit, following the prediction
REACQUIRE-> marker lost: climb a bit and look where the IMM PREDICTS the robot
            went; only if it is not there, back to SCAN

All positions are in the drone's ODOMETRY frame (origin = take-off point on
the robot, z = 0 at the take-off pad); the robot is measured in the same frame,
so the relative geometry used for landing is right even though the odometry
drifts slowly.
"""
import os
import numpy as np
from tracker import IMMTracker


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class LandingMission:
    def __init__(self, free_time, bounds, rng, cruise_h=1.0, cruise_speed=0.6,
                 scan_h=1.9, approach_h=0.7, approach_slope=0.7, scan_rate=0.5,
                 kp=2.0, ki=0.6, lead=0.05, h_blind=0.10, align_go=0.03, align_commit=0.035, h_commit_lost=0.25, err_commit_lost=0.06,
                 align_abort=0.15, lost_timeout=0.8, reacquire_time=3.0,
                 guidance="v4", fresh_s=0.3, k_sigma=2.0, r_descend=0.06, r_confirm=0.045,
                 vz_td=0.3, goaround_s=0.6, h_vis=0.18, vz_final=0.5, r_abort_blind=0.045,
                 h_align=0.14, r_commit=0.02, t_settle=0.10, t_align_max=1.2, imm_q_scale=1.0, trail=0.0, trail_h=0.6, pos_lead=None,
                 ghost_guard=False, ghost_wait=4.0, ghost_r=0.9, ghost_forget=20.0):
        self.n_out, self.t_over, self.xy_meas = 0, 0.0, None      # see _outside
        self.old_guard = os.environ.get('GUARD') == 'old'      # v6.1-v6.5 rule, only for comparison
        self.free_time, self.bounds, self.rng = free_time, np.asarray(bounds, float), rng
        self.cruise_h, self.cruise_speed = cruise_h, cruise_speed
        self.scan_h = scan_h                  # odometry z of the scan height (2.3 m above the floor)
        self.approach_h, self.approach_slope = approach_h, approach_slope
        self.scan_rate = scan_rate
        self.free_wp, self.t_free_wp = None, -1e9
        self.n_scans = 0
        self.kp, self.ki, self.lead, self.h_blind = kp, ki, lead, h_blind
        # pos_lead (22/12): how far ahead the POSITION target is predicted. With the velocity feed-forward
        # and the integral term, a lead leaves the drone v*lead ahead of the pad for good (0.05 s x 0.3 m/s
        # = 1.5 cm, measured +1.5 cm forward in 99 touchdowns). None = same as lead (old behaviour).
        self.pos_lead = lead if pos_lead is None else pos_lead
        self.h_commit_lost, self.err_commit_lost = h_commit_lost, err_commit_lost
        self.n_commit_lost = 0
        self.align_go, self.align_commit, self.align_abort = align_go, align_commit, align_abort
        self.lost_timeout, self.reacquire_time = lost_timeout, reacquire_time
        self.kf = IMMTracker(q_scale=imm_q_scale)
        # trail: while descending in TRACK, aim this far BEHIND the pad centre (opposite to where
        # the forward-pitched camera looks) so the marker stays in the image; 0 = old behaviour
        self.trail, self.trail_h = trail, trail_h
        self.state = "TAKEOFF"
        self.t_state = 0.0
        self.t_last_meas = -1e9
        self.recent = []
        self.i_err = np.zeros(2)
        self.err_f = 1.0
        self.t_prev = None
        self.v_ff = np.zeros(2)
        self.n_lost = 0
        # ghost guard (22/12): the detector can fire on floor patterns / furniture. Ignore targets outside the
        # flying area, and give up a target when the drone stands next to it and still reads no ArUco.
        self.ghost_guard, self.ghost_wait, self.ghost_r, self.ghost_forget = ghost_guard, ghost_wait, ghost_r, ghost_forget
        self.ghosts, self.t_near, self.n_ghosts = [], None, 0
        self.T_frame = 0.0            # measured camera frame period (s); 0 = fixed windows (old behaviour)
        self.t_first_seen = None
        self.t_search_start = None
        self.scan_turned = 0.0
        self.yaw_rate = 0.0
        self.coarse = None            # rough robot xy from the detector (odometry frame)
        self.t_coarse = -1e9
        self.coarse_hits = []
        self.n_coarse = 0
        self.t_first_coarse = None
        # step-8 guidance (v5): descend only on FRESH measurements and when the 2-sigma
        # bound of the predicted touchdown error fits the pad; confirm before cutting motors
        self.guidance = guidance
        self.fresh_s, self.k_sigma = fresh_s, k_sigma
        self.r_descend, self.r_confirm = r_descend, r_confirm
        self.vz_td, self.goaround_s = vz_td, goaround_s
        self.h_vis, self.vz_final, self.r_abort_blind = h_vis, vz_final, r_abort_blind
        self.h_align, self.r_commit, self.t_settle, self.t_align_max = h_align, r_commit, t_settle, t_align_max
        self.t_centred = None
        self.state_align_ok = True
        self.n_align_timeouts = 0
        self.n_goaround = 0
        self.n_gate_holds = 0
        self.last_bound = None

    # ---------------------------------------------------------------- step-8 helpers
    def touchdown_bound(self, t, horizon, err):
        """err + k*sigma of the pad position predicted `horizon` s ahead."""
        if not self.kf.ready:
            return np.inf
        P = self.kf.predict_pos_cov(t + horizon)
        sig = float(np.sqrt(max(np.linalg.eigvalsh(P)[-1], 0.0)))
        self.last_bound = err + self.k_sigma * sig
        return self.last_bound

    def confirm_touchdown(self, t, drone_pos):
        """Called when the feet touch the pad. True = cut the motors, False = go around."""
        if self.guidance != "v5":
            return True
        if not self.kf.ready:
            return False
        target, _ = self.kf.predict(t)
        err = float(np.linalg.norm(target[:2] - drone_pos[:2]))
        # flow-based relative estimate is good to ~1 cm (diag 02/12); the IMM covariance is
        # not calibrated yet (T1: NEES < 2), so the decision uses the estimate itself
        ok = err < self.r_confirm
        if not ok:
            self.n_goaround += 1
            self._set("GOAROUND", t)
        return ok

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

    def _outside(self, t, xy):
        """Can the robot NOT be at xy (odometry frame)? Measured 26/12: away from the robot the odometry drifts only
        0.3-0.6 m in a whole flight; near it the Flow deck sees the robot's back and the frame travels along with it
        (up to 13 m). So the area limits open with the time spent near the robot, not with the flight time."""
        if self.old_guard:
            out = 0.4 + 0.05 * t
            return bool(np.any(xy < self.bounds[0] - out) or np.any(xy > self.bounds[1] + out))
        lost = t - self.t_last_meas
        if self.xy_meas is not None and lost < 15.0 and np.linalg.norm(xy - self.xy_meas) > 1.5 + 0.6 * lost:
            return True                     # the robot walks at 0.4 m/s: it cannot be that far from where it was
        out = 0.8 + 0.35 * self.t_over
        return bool(np.any(xy < self.bounds[0] - out) or np.any(xy > self.bounds[1] + out))

    def step(self, t, drone_pos, drone_yaw, measurements, dt, coarse=()):
        """measurements: ArUco (t, (x, y, z, yaw), sigma); coarse: detector (t, (x, y)).
        Returns (v_cmd xyz in odometry frame, yaw rate)."""
        self.yaw_rate = 0.0
        if t - self.t_last_meas < 1.5:
            self.t_over += dt
        if self.state not in ("TAKEOFF", "FREE"):
            for tc, xy in coarse:
                xy = np.asarray(xy, float)
                if self.ghost_guard:
                    self.ghosts = [(g, tg) for g, tg in self.ghosts if t - tg < self.ghost_forget]
                    out = self._outside(t, xy)
                    self.n_out += int(out)
                    if out \
                            or any(np.linalg.norm(xy - g) < self.ghost_r for g, _ in self.ghosts):
                        continue
                if self.coarse is None or t - self.t_coarse > 2.0:
                    self.coarse = xy.copy()
                else:
                    self.coarse += 0.3 * (xy - self.coarse)
                self.t_coarse = tc
                self.coarse_hits = [x for x in self.coarse_hits if tc - x < max(0.6, 2.5 * self.T_frame)] + [tc]
                self.n_coarse += 1
                if self.t_first_coarse is None:
                    self.t_first_coarse = t
        for tc, p, sig in measurements:            # p = (x, y, z, yaw) of the pad
            if self.state in ("TAKEOFF", "FREE"):
                continue                            # not looking for the robot yet
            self.kf.update(tc, p, sig)
            self.t_last_meas = tc
            self.xy_meas = np.asarray(p, float)[:2].copy()
            self.recent = [x for x in self.recent if tc - x < max(0.4, 2.5 * self.T_frame)] + [tc]
            if self.t_first_seen is None:
                self.t_first_seen = t

        s = self.state
        if s == "TAKEOFF":
            if drone_pos[2] > self.cruise_h - 0.1:
                self._set("FREE", t)
            return np.array([0, 0, 0.4]), 0.0

        if s == "FREE":
            if t - self.t_state > self.free_time:
                self._start_scan(t)
                return np.zeros(3), 0.0
            if self.free_wp is None or np.linalg.norm(self.free_wp - drone_pos[:2]) < 0.15 \
                    or t - self.t_free_wp > 8.0:
                self.free_wp = self.rng.uniform(self.bounds[0], self.bounds[1])
                self.t_free_wp = t
            return self._goto(drone_pos, self.free_wp, self.cruise_h, self.cruise_speed), 0.0

        if s in ("SCAN", "REACQUIRE", "APPROACH") and len(self.recent) >= 2 \
                and t - self.t_last_meas < max(0.3, 2.2 * self.T_frame):
            self._set("TRACK", t)
            self.i_err[:] = 0.0
            s = "TRACK"
        if s in ("SCAN", "REACQUIRE") and len(self.coarse_hits) >= 2 and t - self.t_coarse < max(0.3, 2.2 * self.T_frame):
            self._set("APPROACH", t)
            s = "APPROACH"

        if s == "APPROACH":
            if t - self.t_coarse > 2.0:                 # lost it: look around again
                self._start_scan(t)
                return np.zeros(3), 0.0
            e = self.coarse - drone_pos[:2]
            n = np.linalg.norm(e)
            if self.ghost_guard:
                if n > 1.0 or t - self.t_last_meas < 1.0:
                    self.t_near = None
                elif self.t_near is None:
                    self.t_near = t
                elif t - self.t_near > self.ghost_wait:           # next to it, no ArUco: not the robot
                    self.ghosts.append((self.coarse.copy(), t))
                    self.n_ghosts += 1
                    self.t_near, self.coarse, self.coarse_hits = None, None, []
                    self._start_scan(t)
                    return np.zeros(3), 0.0
            self.yaw_rate = float(np.clip(1.5 * wrap(np.arctan2(e[1], e[0]) - drone_yaw), -1.0, 1.0))
            # Stop ~0.6 m short: from there the forward-pitched camera reads the ArUco.
            # Descend with the distance: from the scan height far away to
            # approach_h (above the take-off pad level) near the robot.
            goal = self.coarse - e / max(n, 1e-6) * 0.6 if n > 0.6 else drone_pos[:2]
            h = float(np.clip(self.approach_h + self.approach_slope * (n - 0.6), self.approach_h, self.scan_h))
            return self._goto(drone_pos, goal, h, 0.8), self.yaw_rate

        if s == "SCAN":
            at_h = abs(drone_pos[2] - self.scan_h) < 0.1
            self.yaw_rate = self.scan_rate if at_h else 0.0      # climb first, then turn
            if at_h:
                self.scan_turned += self.scan_rate * dt
                if self.scan_turned >= 2 * np.pi:                 # a full turn without the robot:
                    self.scan_turned = 0.0                        # keep turning, it will come
                    self.n_scans += 1
            return self._goto(drone_pos, drone_pos[:2], self.scan_h, 0.0), self.yaw_rate

        if s == "REACQUIRE":
            if t - self.t_state > self.reacquire_time:
                self.kf.reset()
                self._start_scan(t)
                return np.zeros(3), 0.0
            target, _ = self.kf.predict(t)
            e = target[:2] - drone_pos[:2]
            self.yaw_rate = float(np.clip(1.5 * wrap(np.arctan2(e[1], e[0]) - drone_yaw), -1, 1)) \
                if np.linalg.norm(e) > 0.3 else 0.0
            # Look where the robot is PREDICTED to be, from a bit higher (wider view).
            return self._goto(drone_pos, target[:2], min(self.scan_h, target[2] + 0.6), 0.8), self.yaw_rate

        if s == "GOAROUND":
            # lift off the edge, keep following the robot, then try again
            target, v_t = self.kf.predict(t)
            e = target[:2] - drone_pos[:2]
            if t - self.t_state > self.goaround_s:
                self._set("TRACK", t)
                self.i_err[:] = 0.0
            return np.array([v_t[0] + self.kp * e[0], v_t[1] + self.kp * e[1], 0.5]), 0.0

        # ---- TRACK / BLIND ----
        target, v_t = self.kf.predict(t + self.lead)
        if self.pos_lead != self.lead:
            target, _ = self.kf.predict(t + self.pos_lead)
        if self.trail > 0 and s == "TRACK":
            h_tr = drone_pos[2] - target[2]
            if self.h_vis + 0.03 < h_tr < self.trail_h:      # below that: centre, v5 alignment as before
                b = self.trail * float(np.clip((self.trail_h - h_tr) / 0.2, 0.0, 1.0))
                target = np.array(target, float)
                sp = float(np.linalg.norm(v_t[:2]))
                u = np.asarray(v_t[:2], float) / sp if sp > 0.1 else np.array([np.cos(drone_yaw), np.sin(drone_yaw)])
                target[:2] -= b * u                          # behind along the GO2 walking direction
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
        if self.trail > 0 and s == "TRACK" and dist <= 0.3 and np.linalg.norm(v_t[:2]) > 0.1:
            # trail mode: turn the drone (and its camera) along the GO2 walking direction, so that
            # "behind" lies along the long back of the robot and the Flow-deck range beam stays on it
            self.yaw_rate = float(np.clip(1.5 * wrap(np.arctan2(v_t[1], v_t[0]) - drone_yaw), -1.0, 1.0))

        if s == "TRACK":
            lost = t - self.t_last_meas
            aligning = self.guidance == "v5" and h < self.h_vis + 0.03 and lost < self.t_align_max
            if lost > self.lost_timeout and h < self.h_commit_lost and lost < 2.5 and not aligning:
                # Lost right above the pad (in the last ~25 cm the marker fills
                # or leaves the image, and the real gait sways): do not fly
                # away and search again - keep following the IMM prediction
                # and rise slowly until the marker is readable again.
                self.n_commit_lost += int(lost - dt_c <= self.lost_timeout)
                return np.array([v_xy[0], v_xy[1], 0.25]), self.yaw_rate
            if lost > self.lost_timeout and not aligning:
                self.n_lost += 1
                self._set("REACQUIRE", t)
                return np.array([v_xy[0], v_xy[1], 0.3]), self.yaw_rate
            settled = t - self.kf.t_first > 0.6
            if self.guidance == "v5" and h < 0.45:
                # Step 8, final approach (decisions 02/12: success < 5 cm, no hardware change):
                # the camera loses the pad below h_vis (~18 cm), but over the robot the Flow deck
                # keeps the pad-relative position to ~1 cm for ~1 s (diag 02/12). So:
                #  1) above h_vis: descend only on FRESH camera measurements;
                #  2) below h_vis: descend to h_align and ALIGN there on the flow-based estimate;
                #  3) drop (BLIND) only when centred and settled; if the camera has been out for
                #     too long, climb back until it sees the pad again.
                if h > self.h_vis + 0.03:
                    if err < self.align_go * (1.0 + 0.7 * np.clip((h - 0.3) / 0.3, 0, 1)) and settled:
                        return np.array([v_xy[0], v_xy[1], -0.3 if h > 0.3 else -0.2]), self.yaw_rate
                    return np.array([v_xy[0], v_xy[1], 0.0]), self.yaw_rate
                if lost > self.t_align_max:
                    self.n_align_timeouts += int(self.state_align_ok)
                    self.state_align_ok = False
                    return np.array([v_xy[0], v_xy[1], 0.25]), self.yaw_rate
                self.state_align_ok = True
                if h > self.h_align + 0.01:
                    vz = -0.2 if err < 0.03 else 0.0
                    return np.array([v_xy[0], v_xy[1], vz]), self.yaw_rate
                # at the alignment height: drop only when centred for a while
                if dist < self.r_commit and self.err_f < self.r_commit:
                    self.t_centred = self.t_centred if self.t_centred is not None else t
                else:
                    self.t_centred = None
                if self.t_centred is not None and t - self.t_centred >= self.t_settle:
                    self._set("BLIND", t)
                    self.t_centred = None
                    return np.array([v_xy[0], v_xy[1], -self.vz_final]), self.yaw_rate
                self.n_gate_holds += 1
                vz = 0.1 if h < self.h_align - 0.02 else 0.0
                return np.array([v_xy[0], v_xy[1], vz]), self.yaw_rate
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

        if self.guidance == "v5":
            # final blind descent: abort early (go around) if the prediction drifts away
            if err > self.r_abort_blind and h > 0.06:
                self.n_goaround += 1
                self._set("GOAROUND", t)
                return np.array([v_xy[0], v_xy[1], 0.5]), self.yaw_rate
            return np.array([v_xy[0], v_xy[1], -self.vz_final]), self.yaw_rate
        if err > 0.08:
            self._set("TRACK", t)
            return np.array([v_xy[0], v_xy[1], 0.4]), self.yaw_rate
        return np.array([v_xy[0], v_xy[1], -0.4]), self.yaw_rate
