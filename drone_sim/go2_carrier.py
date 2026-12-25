"""Pose + velocity of the landing pad on the GO2's back, as a function of time.

Two sources:
  SyntheticGait   - straight line / arc at constant speed plus gait oscillation
                    (heave, roll, pitch at the stepping frequency). Used until a real
                    fastf recording is plugged in.
  RecordingCarrier- interpolates a drone_sim GO2 recording (base pose over time) and adds
                    the pad offset; velocities by finite differences.
Both return (pad_centre_pos, quat_wxyz, lin_vel_world, ang_vel_body) for CFPhysics.
"""
import numpy as np


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def R_to_quat(R):
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])


def _pose_and_twist(pose_fn, t, h=1e-4):
    p0, R0 = pose_fn(t)
    p1, R1 = pose_fn(t + h)
    v = (p1 - p0) / h
    W = R0.T @ (R1 - R0) / h                     # skew(omega_body)
    w_b = np.array([W[2, 1] - W[1, 2], W[0, 2] - W[2, 0], W[1, 0] - W[0, 1]]) / 2
    return p0, R_to_quat(R0), v, w_b


class SyntheticGait:
    def __init__(self, speed=0.4, yaw_rate=0.0, heading=0.0, start=(0, 0), pad_z=0.40,
                 f_gait=2.0, heave=0.01, roll_amp_deg=3.0, pitch_amp_deg=2.0, phase=0.0):
        self.__dict__.update(locals())
        del self.__dict__["self"]

    def pose(self, t):
        psi = self.heading + self.yaw_rate * t
        if abs(self.yaw_rate) < 1e-6:
            x = self.start[0] + self.speed * t * np.cos(self.heading)
            y = self.start[1] + self.speed * t * np.sin(self.heading)
        else:
            r = self.speed / self.yaw_rate
            x = self.start[0] + r * (np.sin(psi) - np.sin(self.heading))
            y = self.start[1] - r * (np.cos(psi) - np.cos(self.heading))
        w = 2 * np.pi * self.f_gait
        z = self.pad_z + self.heave * np.sin(w * t + self.phase)
        roll = np.radians(self.roll_amp_deg) * np.sin(w * t / 2 + self.phase)      # trot: roll at half freq
        pitch = np.radians(self.pitch_amp_deg) * np.sin(w * t + self.phase + 1.0)
        return np.array([x, y, z]), rpy_to_R(roll, pitch, psi)

    def __call__(self, t):
        return _pose_and_twist(self.pose, t)


class RecordingCarrier:
    """rec: dict with 't' (N,), 'base_pos' (N,3), 'base_quat' (N,4 wxyz). pad_offset in the base frame."""

    def __init__(self, t, base_pos, base_quat, pad_offset=(0.0, 0.0, 0.092), t0=0.0):
        self.t, self.P, self.Q = np.asarray(t), np.asarray(base_pos), np.asarray(base_quat)
        self.off = np.asarray(pad_offset)
        self.t0 = t0

    @staticmethod
    def _q2R(q):
        w, x, y, z = q / np.linalg.norm(q)
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def pose(self, t):
        tt = np.clip(t + self.t0, self.t[0], self.t[-1])
        i = int(np.clip(np.searchsorted(self.t, tt) - 1, 0, len(self.t) - 2))
        a = (tt - self.t[i]) / max(self.t[i + 1] - self.t[i], 1e-9)
        P = (1 - a) * self.P[i] + a * self.P[i + 1]
        q0, q1 = self.Q[i], self.Q[i + 1] * (1 if np.dot(self.Q[i], self.Q[i + 1]) >= 0 else -1)
        R = self._q2R((1 - a) * q0 + a * q1)
        return P + R @ self.off, R

    def __call__(self, t):
        return _pose_and_twist(self.pose, t)
