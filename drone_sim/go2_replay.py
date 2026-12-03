"""Replays a GO2 recording made with record_go2.py (trained policy, real
physics on the PGTT test terrain) inside drone_sim.

Same interface as RandomGO2: step(dt) -> (pos, quat, legs, tilt_deg), plus
.pos, .yaw, .v_world, .ground. Each episode starts at a random moment of the
recording where the robot has been standing still for a moment (so the drone
can take off from its back). The recording does NOT loop: when it runs out
(usually because the robot fell) .ended is set and the episode must stop.
"""
import numpy as np

from sim_scene import ground_height


class ReplayGO2:
    def __init__(self, rec, rng, wait=2.0, min_left=120.0):
        self.q = rec["qpos"]
        self.vel = rec["vel"]
        self.tilt = rec["tilt"]
        self.dt = float(rec["dt"])
        cmd = rec["cmd"]
        n = len(self.q)
        # Candidate starts: the robot is stopped now and stays near its spot for `wait` s.
        k_wait = int(wait / self.dt)
        still = np.linalg.norm(cmd, axis=1) < 1e-6
        ok = [k for k in range(n - k_wait - 1) if still[k] and
              np.linalg.norm(self.q[k + k_wait, :2] - self.q[k, :2]) < 0.05]
        # prefer starts that leave enough recording for a whole episode (~120 s), so the
        # episode does not end with 'recording_end' because the start was drawn too late
        long_ok = [k for k in ok if (n - k) * self.dt >= min_left]
        pool = long_ok or ok
        if pool:
            self.k0 = int(rng.choice(pool))
        elif still.any():
            # recordings of a policy that never stops (fastf) are only still at the very start
            self.k0 = int(np.argmax(still))
        else:
            self.k0 = int(rng.integers(0, max(1, n - 1)))
        self.t = 0.0
        self.t_next = 0.0                 # (interface of RandomGO2, unused)
        self.ended = False
        self.fell = bool(self.tilt[-1] > 45.0)  # record_go2.py stops at a fall
        self._update(0.0)

    def _idx(self, t):
        f = self.k0 + t / self.dt
        n = len(self.q)
        if f >= n - 1:
            self.ended = True
            f = n - 1.000001
        k = int(f)
        return k, f - k

    def _update(self, t):
        k, a = self._idx(t)
        q0, q1 = self.q[k], self.q[k + 1]
        self.pos = (1 - a) * q0[:3] + a * q1[:3]
        qa, qb = q0[3:7], q1[3:7]
        if np.dot(qa, qb) < 0:
            qb = -qb
        quat = (1 - a) * qa + a * qb
        self.quat = quat / np.linalg.norm(quat)
        self.legs = (1 - a) * q0[7:19] + a * q1[7:19]
        self.v_world = (1 - a) * self.vel[k][:2] + a * self.vel[k + 1][:2]
        w, x, y, z = self.quat
        self.yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.tilt_deg = float((1 - a) * self.tilt[k] + a * self.tilt[k + 1])
        self.ground = ground_height(*self.pos[:2])

    def step(self, dt):
        self.t += dt
        self._update(self.t)
        return self.pose()

    def pose(self, moving=None):
        return self.pos.copy(), self.quat.copy(), self.legs.copy(), self.tilt_deg
