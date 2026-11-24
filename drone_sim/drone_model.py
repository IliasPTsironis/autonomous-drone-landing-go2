"""Simplified Crazyflie (no Lighthouse).

The onboard loops follow a velocity command (xy) and a vertical speed command,
but they can only use what the drone ESTIMATES about itself (estimator.py,
fed by the Flow deck). The true state is integrated here; the gap between the
two is exactly what the Flow-deck estimator has to keep small.
"""
import numpy as np

G = 9.81


class SimDrone:
    def __init__(self, rng, start, tau=0.25, a_max=3.0, v_max=1.0, vz_max=0.5, wind=0.15,
                 acc_noise=0.05):
        self.rng = rng
        self.tau, self.a_max = tau, a_max
        self.v_max, self.vz_max = v_max, vz_max     # posCtlPid.xyVelMax = 1 m/s
        self.wind, self.acc_noise = wind, acc_noise
        self.pos = np.array(start, float)
        self.vel = np.zeros(3)
        self.acc = np.zeros(3)
        self.dist = np.zeros(3)
        self.yaw = 0.0
        self.yaw_rate_max = 1.5          # rad/s

    def step(self, v_cmd, v_est, dt, yaw_rate=0.0):
        """v_cmd: (vx, vy, vz) in the odometry frame; yaw_rate (rad/s) from the gyro loop."""
        self.yaw += float(np.clip(yaw_rate, -self.yaw_rate_max, self.yaw_rate_max)) * dt
        v_cmd = np.array(v_cmd, float)[:3]
        n = np.linalg.norm(v_cmd[:2])
        if n > self.v_max:
            v_cmd[:2] *= self.v_max / n
        v_cmd[2] = np.clip(v_cmd[2], -self.vz_max, self.vz_max)
        a = (v_cmd - v_est) / self.tau
        an = np.linalg.norm(a)
        if an > self.a_max:
            a *= self.a_max / an
        self.dist += -self.dist * dt / 1.0 + self.rng.normal(0, self.wind * np.sqrt(dt), 3)
        self.acc = a + self.dist * np.array([1, 1, 0.3])
        self.vel += self.acc * dt
        self.pos += self.vel * dt

    def imu_acc(self):
        """Accelerometer (gravity removed, attitude known): true acc + noise."""
        return self.acc + self.rng.normal(0, self.acc_noise, 3)

    def attitude(self):
        """roll, pitch (body frame) needed for the current acceleration."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        ab = np.array([c * self.acc[0] + s * self.acc[1], -s * self.acc[0] + c * self.acc[1]])
        return -np.arctan2(ab[1], G), np.arctan2(ab[0], G)

    def R(self):
        r, p = self.attitude()
        cr, sr, cp, sp = np.cos(r), np.sin(r), np.cos(p), np.sin(p)
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        return Rz @ Ry @ Rx

    def quat(self):
        import mujoco
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.R().ravel())
        return q
