"""GO2 motion estimation and prediction from the ArUco detections only.

IMM (Interacting Multiple Model) with two body-twist models. State
    s = [x, y, yaw, u, w, r]
x, y, yaw: pad pose (drone odometry frame); u, w: forward / lateral speed in
the robot frame; r: yaw rate. Both models move the robot with a constant
twist (so a turning robot is predicted on an arc, not a straight line):
  M0 "steady"   - small process noise: the robot keeps its command,
  M1 "maneuver" - large process noise: the random command just changed.
The IMM runs both EKFs and weighs them by how well each explains the camera
measurements; the prediction uses the mixed estimate.
Measurement: [x, y, yaw] of the pad from solvePnP (yaw from the marker axes).
The pad height z is low-pass filtered separately.
"""
import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def f_twist(s, dt):
    x, y, th, u, w, r = s
    n = max(1, int(np.ceil(dt / 0.05)))
    h = dt / n
    for _ in range(n):
        c, sn = np.cos(th + 0.5 * r * h), np.sin(th + 0.5 * r * h)
        x += (u * c - w * sn) * h
        y += (u * sn + w * c) * h
        th += r * h
    return np.array([x, y, wrap(th), u, w, r])


def F_twist(s, dt):
    x, y, th, u, w, r = s
    c, sn = np.cos(th), np.sin(th)
    F = np.eye(6)
    F[0, 2] = (-u * sn - w * c) * dt
    F[1, 2] = (u * c - w * sn) * dt
    F[0, 3], F[0, 4] = c * dt, -sn * dt
    F[1, 3], F[1, 4] = sn * dt, c * dt
    F[2, 5] = dt
    return F


class EKF:
    def __init__(self, q_twist):
        self.q = np.asarray(q_twist, float)       # (u, w, r) noise spectral densities
        self.s = None
        self.P = None

    def Q(self, dt):
        Q = np.zeros((6, 6))
        Q[3:, 3:] = np.diag(self.q) * dt
        Q[:3, :3] = np.diag([self.q[0], self.q[1], self.q[2]]) * dt ** 3 / 3
        return Q

    def predict(self, dt):
        F = F_twist(self.s, dt)
        self.s = f_twist(self.s, dt)
        self.P = F @ self.P @ F.T + self.Q(dt)

    def update(self, z, R):
        H = np.zeros((3, 6)); H[0, 0] = H[1, 1] = H[2, 2] = 1
        y = z - self.s[:3]
        y[2] = wrap(y[2])
        S = H @ self.P @ H.T + R
        Si = np.linalg.inv(S)
        K = self.P @ H.T @ Si
        self.s = self.s + K @ y
        self.s[2] = wrap(self.s[2])
        self.P = (np.eye(6) - K @ H) @ self.P
        # Gaussian likelihood of this measurement under the model
        return float(np.exp(-0.5 * y @ Si @ y) / np.sqrt(np.linalg.det(2 * np.pi * S))), float(y @ Si @ y)


class IMMTracker:
    def __init__(self, q_steady=(0.02, 0.01, 0.02), q_man=(0.6, 0.3, 0.8),
                 p_stay=(0.98, 0.90), gate=5.0, q_scale=1.0):
        # q_scale: common factor on both models' process noise (step 7 calibration, T1)
        self.q_scale = float(q_scale)
        self.models = [EKF(np.asarray(q_steady) * q_scale), EKF(np.asarray(q_man) * q_scale)]
        self.mu = np.array([0.8, 0.2])
        p0, p1 = p_stay
        self.PI = np.array([[p0, 1 - p0], [1 - p1, p1]])
        self.gate = gate
        self.t = None
        self.z = None
        self.t_first = None
        self.rejected = 0
        self.n_updates = 0

    @property
    def ready(self):
        return self.t is not None

    def reset(self):
        self.t = None

    def _init(self, t, m, sigma):
        for M in self.models:
            M.s = np.array([m[0], m[1], m[3], 0.0, 0.0, 0.0])
            M.P = np.diag([sigma ** 2, sigma ** 2, 0.05 ** 2, 0.3 ** 2, 0.2 ** 2, 0.4 ** 2])
        self.mu = np.array([0.8, 0.2])
        self.t, self.z, self.t_first, self.n_updates, self.rejected = t, m[2], t, 1, 0

    def update(self, t, meas, sigma):
        """meas = (x, y, z, yaw) of the pad centre, captured at time t."""
        m = np.asarray(meas, float)
        if self.t is None:
            self._init(t, m, sigma)
            return True
        dt = max(t - self.t, 1e-3)
        # 1) mixing
        c = self.PI.T @ self.mu
        W = (self.PI * self.mu[:, None]) / c[None, :]          # W[i, j] = P(i | j)
        mixed = []
        for j in range(2):
            s0 = sum(W[i, j] * self.models[i].s for i in range(2))
            s0[2] = self.models[0].s[2] + sum(W[i, j] * wrap(self.models[i].s[2] - self.models[0].s[2])
                                              for i in range(2))
            P0 = np.zeros((6, 6))
            for i in range(2):
                d = self.models[i].s - s0; d[2] = wrap(d[2])
                P0 += W[i, j] * (self.models[i].P + np.outer(d, d))
            mixed.append((s0, P0))
        for M, (s0, P0) in zip(self.models, mixed):
            M.s, M.P = s0, P0
            M.predict(dt)
        # 2) gate on the steady model's innovation
        R = np.diag([sigma ** 2, sigma ** 2, (0.03 + 2 * sigma) ** 2])
        z = np.array([m[0], m[1], m[3]])
        y = z - self.models[1].s[:3]; y[2] = wrap(y[2])
        S = self.models[1].P[:3, :3] + R
        if y @ np.linalg.solve(S, y) > self.gate ** 2:
            self.rejected += 1
            self.t = t
            if self.rejected >= 3:
                self._init(t, m, sigma)
            return False
        self.rejected = 0
        # 3) update + model probabilities
        L = np.array([M.update(z, R)[0] for M in self.models]) + 1e-300
        self.mu = c * L
        self.mu /= self.mu.sum()
        self.t = t
        self.z += 0.3 * (m[2] - self.z)
        self.n_updates += 1
        return True

    def state(self):
        s = sum(mu * M.s for mu, M in zip(self.mu, self.models))
        s[2] = self.models[0].s[2] + sum(mu * wrap(M.s[2] - self.models[0].s[2])
                                         for mu, M in zip(self.mu, self.models))
        return s

    def predict(self, t_future, max_horizon=1.5):
        """Pad position (x, y, z) and ground velocity (vx, vy) at t_future."""
        dt = float(np.clip(t_future - self.t, 0.0, max_horizon))
        s = f_twist(self.state(), dt)
        c, sn = np.cos(s[2]), np.sin(s[2])
        v = np.array([s[3] * c - s[4] * sn, s[3] * sn + s[4] * c])
        return np.array([s[0], s[1], self.z]), v

    def predict_pos_cov(self, t_future, max_horizon=1.5):
        """2x2 covariance of the pad position predicted to t_future (mixture of the
        two models, moment-matched). It grows with the time since the last camera
        measurement, which is what the step-8 guidance gates on."""
        import copy
        dt = float(np.clip(t_future - self.t, 0.0, max_horizon))
        xs, Ps = [], []
        for M in self.models:
            m = copy.deepcopy(M)
            if dt > 0:
                m.predict(dt)
            xs.append(m.s[:2]); Ps.append(m.P[:2, :2])
        xb = sum(mu * x for mu, x in zip(self.mu, xs))
        return sum(mu * (P + np.outer(x - xb, x - xb)) for mu, x, P in zip(self.mu, xs, Ps))

    @property
    def x(self):
        """[x, y, vx, vy] now (same shape as the v2 Kalman, for logging)."""
        p, v = self.predict(self.t)
        return np.r_[p[:2], v]
