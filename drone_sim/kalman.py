"""Kalman filter for the GO2 position and velocity (constant-velocity model).

Idea in two lines:
  predict: "if the robot keeps its current velocity, after dt it will be here"
  update : "the camera says it is there" -> blend the two, trusting more
           whichever is less uncertain.
Besides a smoothed position, it gives the robot VELOCITY (never measured
directly) and can predict where the robot will be a bit later, also when some
camera frames are missing.

State x = [px, py, vx, vy] in the world (Lighthouse) frame; the pad height z
is smoothed separately with a simple low-pass.
"""
import numpy as np


class ConstantVelocityKF:
    def __init__(self, q_acc=0.02, gate=5.0):
        self.q = q_acc        # how much the robot can change velocity (m/s^2)^2/Hz
        self.gate = gate      # reject measurements further than this many sigmas
        self.x = None
        self.P = None
        self.t = None
        self.z = None
        self.n_updates = 0
        self.t_first = None
        self.rejected = 0

    @property
    def ready(self):
        return self.x is not None

    def _F_Q(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.q
        Q1 = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = Q1
        Q[np.ix_([1, 3], [1, 3])] = Q1
        return F, Q

    def reset(self):
        self.x = None

    def update(self, t, meas_xyz, sigma):
        """Camera measurement of the pad centre (world frame) taken at time t."""
        p = np.asarray(meas_xyz, float)
        R = np.eye(2) * sigma ** 2
        if self.x is None:
            self.x = np.array([p[0], p[1], 0.0, 0.0])
            self.P = np.diag([sigma ** 2, sigma ** 2, 0.3 ** 2, 0.3 ** 2])
            self.t, self.z, self.n_updates, self.t_first = t, p[2], 1, t
            return True
        F, Q = self._F_Q(t - self.t)
        x = F @ self.x
        P = F @ self.P @ F.T + Q
        H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
        y = p[:2] - H @ x
        S = H @ P @ H.T + R
        if y @ np.linalg.solve(S, y) > self.gate ** 2:      # outlier
            self.rejected += 1
            if self.rejected >= 3:      # robot did something unexpected: restart
                self.x = None
                return self.update(t, meas_xyz, sigma)
            return False
        self.rejected = 0
        K = P @ H.T @ np.linalg.inv(S)
        self.x = x + K @ y
        self.P = (np.eye(4) - K @ H) @ P
        self.t = t
        self.z += 0.3 * (p[2] - self.z)
        self.n_updates += 1
        return True

    def predict(self, t_future, max_horizon=1.5):
        """Where will the robot be at time t_future? (does not change the filter)"""
        dt = min(t_future - self.t, max_horizon)
        pos = self.x[:2] + self.x[2:] * dt
        return np.array([pos[0], pos[1], self.z]), self.x[2:].copy()

    def pos_std(self):
        return float(np.sqrt(max(self.P[0, 0], self.P[1, 1])))
