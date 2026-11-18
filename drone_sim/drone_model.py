"""Simplified Crazyflie: the controller gives a velocity command, the onboard
velocity loop follows it with a lag and acceleration limit.

Why the drone needs to know where it is:
the onboard loop can only follow a velocity command if it can MEASURE its own
velocity. With Lighthouse it can (small noise). Without any positioning deck
(no Lighthouse / Flow deck) the estimate comes from the IMU only and gets a
slowly growing bias -> the drone slides away while it believes it is still,
and the height (barometer) wanders. Run with --no-lighthouse to see it.
"""
import numpy as np

G = 9.81


class SimDrone:
    def __init__(self, rng, start, lighthouse=True, tau=0.25, a_max=3.0,
                 v_max=1.0, vz_max=0.5, wind=0.15):
        self.rng = rng
        self.lighthouse = lighthouse
        self.tau, self.a_max = tau, a_max
        self.v_max, self.vz_max = v_max, vz_max
        self.wind = wind
        self.pos = np.array(start, float)
        self.vel = np.zeros(3)
        self.acc = np.zeros(3)
        self.dist = np.zeros(3)        # air disturbance (acceleration)
        self.v_bias = np.zeros(3)      # velocity-estimate error without Lighthouse
        self.est_pos = self.pos.copy()
        self.z_err = 0.0               # barometer error

    def step(self, v_cmd, dt):
        v_cmd = np.array(v_cmd, float)
        n = np.linalg.norm(v_cmd[:2])
        if n > self.v_max:
            v_cmd[:2] *= self.v_max / n
        v_cmd[2] = np.clip(v_cmd[2], -self.vz_max, self.vz_max)

        # Estimation error of the drone's own velocity.
        if self.lighthouse:
            v_err = self.rng.normal(0, 0.02, 3)
        else:
            self.v_bias += self.rng.normal(0, 0.04 * np.sqrt(dt), 3)
            self.v_bias[2] *= 0.0           # z handled by the barometer below
            v_err = self.v_bias + self.rng.normal(0, 0.03, 3)
        v_est = self.vel + v_err

        a = (v_cmd - v_est) / self.tau
        an = np.linalg.norm(a)
        if an > self.a_max:
            a *= self.a_max / an
        # Air disturbance: random, slowly varying push.
        self.dist += -self.dist * dt / 1.0 + self.rng.normal(0, self.wind * np.sqrt(dt), 3)
        self.acc = a + self.dist * np.array([1, 1, 0.3])
        self.vel += self.acc * dt
        self.pos += self.vel * dt

        # What the drone believes about its own position.
        if self.lighthouse:
            self.est_pos = self.pos + self.rng.normal(0, 0.005, 3)
        else:
            self.est_pos[:2] += (self.vel[:2] + v_err[:2]) * dt
            self.z_err += -self.z_err * dt / 20 + self.rng.normal(0, 0.08 * np.sqrt(dt))
            self.est_pos[2] = self.pos[2] + self.z_err

    def attitude(self):
        """Roll/pitch the real drone needs for the current acceleration."""
        pitch = np.arctan2(self.acc[0], G)
        roll = -np.arctan2(self.acc[1], G)
        return roll, pitch

    def quat(self):
        r, p = self.attitude()
        cr, sr, cp, sp = np.cos(r / 2), np.sin(r / 2), np.cos(p / 2), np.sin(p / 2)
        return np.array([cr * cp, sr * cp, cr * sp, -sr * sp])   # yaw = 0
