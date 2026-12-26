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


class WindowSurfaceEstimator(NaiveEstimator):
    """"surface2" (22/12/2026). Same idea as SurfaceAwareEstimator (ToF = z - surf), but the decision
    "did the SURFACE change or did the DRONE move?" is taken on a window of samples, not on one.

    Causes of height error found in SurfaceAwareEstimator:
    1) Take-off: on the robot's back the ToF is blind (< 3 cm) and the IMU was integrated freely, so a
       robot that moves before lift-off gave a false climb (up to ~70 cm). Here the drone is "sitting"
       (velocity 0, height = ToF) until it is more than 8 cm above the back.
    2) Small steps: one sample against 5 sigma needs 10 cm at 1 m and 16 cm at 2.3 m, so the 5-10 cm
       steps of the terrain leaked into z. Here the last W samples (0.5 s) of the ToF are compared with
       the IMU prediction by a generalised likelihood-ratio test (Willsky & Jones): a step of a few cm is
       found because it is seen by many samples. Its size is refined when the window is centred on it.
    A Kalman filter [z, vz, accelerometer bias] lives at the old end of the window, where the surface is
    already decided; the present state is that filter + all the ToF of the window + the IMU.
    Over the robot, below h_follow, the height must follow the moving back, so there the old fast update
    is used unchanged (the landing guidance was tuned on it)."""
    surface_aware = True

    imu_check = True                                  # see _imu_check
    slope_wait = 0                                    # samples, see _slope_net (0: s15 showed no gain from waiting)

    def __init__(self, start, W=80, score=4.5, d_min=0.02, tof_std=0.004, tof_rel=0.01, acc_sd=0.5,
                 bias_sd=0.05, v_infl=0.15, h_follow=0.8, lift_n=3, h_lift=0.08, chi_max=2.5,
                 jump_min=0.04, jump_sigma=5.0, confirm=2, **kw):
        super().__init__(start, **kw)
        self.W, self.score, self.d_min = W, score, d_min
        self.tof_std, self.tof_rel, self.acc_sd, self.bias_sd = tof_std, tof_rel, acc_sd, bias_sd
        self.v_infl, self.h_follow, self.chi_max = v_infl, h_follow, chi_max
        self.jump_min, self.jump_sigma, self.confirm = jump_min, jump_sigma, confirm
        self._pending, self.n_reinit = 0, 0
        self.sitting, self.lift_n, self.h_lift, self._valid = True, lift_n, h_lift, 0
        self.follow = False
        self.bias, self.var_b = 0.0, bias_sd ** 2
        # safety nets (22/12, evening): see _slope_net and _rest
        self.hh, self.last_h, self.n_low, self.n_slope_fix, self.n_rest = [], 1.0, 0, 0, 0
        self.baro0, self.t_blind, self.hist, self.n_up = None, 0.0, [], 0
        self.vref, self.n_dis, self.n_imu_clamp, self.t_fly = 0.0, 0, 0, 0.0
        self._restart(0.3)

    # ------------------------------------------------------------------ safety nets
    ACC_UP, ACC_DOWN, ACC_XY = 9.0, 12.0, 8.0     # m/s^2: more than the motors / gravity can give = an impact

    def _slope_net(self, h, dt, n=20, gap=0.6):
        """A surface changes in STEPS; a ToF that falls smoothly means that the DRONE falls. If the slope of the
        last 0.2 s disagrees with our vertical speed by > 0.6 m/s, believe the ToF. Catches a wrong velocity
        from any cause before the controller cuts the thrust for long."""
        self.hh.append(np.nan if h is None else h)
        self.hh = self.hh[-n:]
        if len(self.hh) < n:
            return
        y = np.array(self.hh)
        if not np.isfinite(y).all():
            return
        x = dt * (np.arange(n) - (n - 1) / 2)
        k = float(x @ y / (x @ x))
        r = y - y.mean() - k * x
        sig = self.tof_std + self.tof_rel * float(y.mean())
        if np.abs(r).max() > 4.0 * sig + 0.01 or abs(k) < gap or abs(k - self.v[2]) < gap:
            self.n_up = 0
            return
        if k > self.v[2]:                             # "we climb": wrong here = thrust cut. The beam sliding down the side
            self.n_up += 1                            # of the robot looks the same for 0.3 s, so wait for 0.4 s more
            if self.n_up < self.slope_wait:
                return
        self.n_up = 0
        self.v[2] = k
        self.surf = self.p[2] - h
        self._restart(0.15, 0.02)
        self.hh = []
        self.n_slope_fix += 1

    def _imu_check(self, acc_z, dt, up=0.15, tau=1.5, n_max=100, t_lift=1.5):
        """The vertical speed cannot change without an acceleration. vref = IMU integral that follows the filter slowly
        (tau). When the beam slides over the edge of the robot the ToF makes the filter believe in a climb; the
        controller then cuts the thrust and the drone falls (23/12). The IMU felt nothing, so limit the CLIMB.
        Only the climb: a fall is never hidden (24/12, seed 9037: a wrong vref after lift-off hid a real fall), and not
        in the first 1.5 s of flight, when the speed at lift-off is not known yet.
        If they disagree for 1 s the IMU integral is the wrong one (after a bump): start it again."""
        self.t_fly += dt
        if self.t_fly < t_lift:
            self.vref = self.v[2]
            return
        self.vref += (acc_z - self.bias) * dt
        d = self.v[2] - self.vref
        self.n_dis = self.n_dis + 1 if d > up else 0
        if self.n_dis > n_max:
            self.vref, self.n_dis = self.v[2], 0
        elif self.n_dis:
            self.v[2] = self.vref + up
            self.n_imu_clamp += 1
        self.vref += dt / tau * (self.v[2] - self.vref)

    def _rest(self, h):
        """True while the feet are on something (ToF < 4.5 cm, or blind after having been that low) for 0.15 s:
        then we are not flying, and the IMU must not be integrated."""
        low = h < 0.045 if h is not None else self.last_h < 0.06
        if h is not None:
            self.last_h = h
        self.n_low = self.n_low + 1 if low else 0
        return self.n_low >= 15

    # ------------------------------------------------------------------ window helpers
    def _restart(self, sd_v, sd_z=0.01):
        self.x = np.array([self.p[2], self.v[2], self.bias])
        self.P = np.diag([sd_z ** 2, sd_v ** 2, self.var_b])
        self.h, self.sf, self.a = [], [], []       # ToF height (nan = invalid), surface, vertical acceleration
        self.steps = []                            # window indices where a surface step starts
        self.age = 0

    def _window(self, dt):
        """ToF - prediction for every sample, regressors of the filter error, weights."""
        h, a = np.array(self.h), np.array(self.a) - self.x[2]
        v = self.x[1] + np.cumsum(a) * dt
        z = self.x[0] + np.cumsum(v) * dt
        ok = h == h
        w = np.where(ok, 1.0 / (self.tof_std + self.tof_rel * np.where(ok, h, 1.0)) ** 2, 0.0)
        D = np.where(ok, h + np.array(self.sf) - z, 0.0)
        tau = dt * np.arange(1, len(h) + 1)
        H = np.stack([np.ones(len(h)), tau, -0.5 * tau ** 2], 1)
        return D, w, H, z, v, tau

    def _shift(self, k, delta):
        for i in range(k, len(self.sf)):
            self.sf[i] -= delta
        self.surf -= delta

    def _find_step(self, D, w, H):
        """GLR test: (index, size, chi2 per sample after the step) of the most likely step, or None."""
        P = self.P + np.diag([0.0, self.v_infl ** 2, 0.0])
        Hw = H * w[:, None]
        Mi = np.linalg.inv(np.linalg.inv(P) + H.T @ Hw)
        y = w * D - Hw @ (Mi @ (Hw.T @ D))
        num = np.cumsum(y[::-1])[::-1]
        g = np.cumsum(Hw[::-1], 0)[::-1]
        den = np.cumsum(w[::-1])[::-1] - np.einsum("ij,jk,ik->i", g, Mi, g)
        cnt = np.cumsum((w > 0)[::-1])[::-1]
        good = (cnt >= 2) & (den > 1e-9)
        good[0] = False
        sc = np.where(good, np.abs(num) / np.sqrt(np.maximum(den, 1e-9)), 0.0)
        k = int(np.argmax(sc))
        if sc[k] < self.score or abs(num[k] / den[k]) < self.d_min:
            return None
        chi = (float(D @ y) - sc[k] ** 2) / max(1, int((w > 0).sum()) - 1)
        return k, float(num[k] / den[k]), chi

    def _refine(self, dt):
        """Joint least squares of all steps in the window (filter error as a prior)."""
        D, w, H, *_ = self._window(dt)
        A = np.hstack([H] + [(np.arange(len(D)) >= q).astype(float)[:, None] for q in self.steps])
        N = A.T @ (A * w[:, None])
        N[:3, :3] += np.linalg.inv(self.P + np.diag([0.0, self.v_infl ** 2, 0.0]))
        N[3:, 3:] += np.eye(len(self.steps)) / 0.05 ** 2
        c = np.linalg.solve(N, A.T @ (w * D))
        for q, dl in zip(list(self.steps), c[3:]):
            self._shift(q, float(dl))

    def _pop(self, dt):
        """Oldest sample leaves the window: IMU step, then Kalman update with its ToF."""
        h, sf, a = self.h.pop(0), self.sf.pop(0), self.a.pop(0)
        v = self.x[1] + (a - self.x[2]) * dt
        self.x = np.array([self.x[0] + v * dt, v, self.x[2]])
        F = np.array([[1, dt, -dt * dt], [0, 1, -dt], [0, 0, 1.0]])
        self.P = F @ self.P @ F.T + np.diag([0.0, (self.acc_sd * dt) ** 2, 1e-4 ** 2])
        if h == h:
            K = self.P[:, 0] / (self.P[0, 0] + (self.tof_std + self.tof_rel * h) ** 2)
            self.x = self.x + K * (h + sf - self.x[0])
            self.P = self.P - np.outer(K, self.P[0])
            self.P = 0.5 * (self.P + self.P.T)
        self.steps = [k - 1 for k in self.steps if k > 1]

    def _z_window(self, h, acc_z, dt):
        self.h.append(np.nan if h is None else h); self.sf.append(self.surf); self.a.append(acc_z)
        self.age += 1
        for _ in range(3):
            if np.isfinite(self.h).sum() < 7:
                if h is not None:                              # too few samples for the test: gate the newest one
                    D, w, H, *_ = self._window(dt)
                    gate = 5.0 * np.sqrt(1.0 / w[-1] + H[-1] @ self.P @ H[-1])
                    if abs(D[-1]) > max(0.05, gate):
                        self._shift(len(self.h) - 1, float(D[-1]))
                        self.jumps += 1
                break
            D, w, H, *_ = self._window(dt)
            f = self._find_step(D, w, H)
            if f is None:
                break
            k, delta, chi = f
            if chi > self.chi_max and abs(delta) < 0.15:
                # one step does not explain the window: the filter itself is off -> trust the ToF
                self.P = self.P + np.diag([0.02 ** 2, 0.3 ** 2, 0.0])
                self.n_reinit += 1
                break
            self._shift(k, delta)
            if not any(abs(k - q) <= 3 for q in self.steps):
                self.steps = sorted(self.steps + [k])
                self.jumps += 1
        if self.W // 2 in self.steps:
            self._refine(dt)
        W = min(self.W, 6 + self.age // 2)           # short window right after a (re)start
        while len(self.h) > W:
            self._pop(dt)
        D, w, H, z, v, tau = self._window(dt)
        dx = np.linalg.solve(np.linalg.inv(self.P) + H.T @ (H * w[:, None]), H.T @ (w * D))
        self.p[2] = z[-1] + H[-1] @ dx
        self.v[2] = v[-1] + dx[1] - tau[-1] * dx[2]
        self.bias, self.var_b = float(np.clip(self.x[2], -0.3, 0.3)), float(self.P[2, 2])

    def _z_follow(self, h, acc_z, dt):
        """Low over the robot: the update of SurfaceAwareEstimator, unchanged."""
        self.v[2] += acc_z * dt
        self.p[2] += self.v[2] * dt
        if h is None:
            return
        r = (h + self.surf) - self.p[2]
        if abs(r) > max(self.jump_min, self.jump_sigma * (self.tof_sigma + 0.01 * h)):
            self._pending += 1
            if self._pending >= self.confirm:
                self.surf -= r
                self.jumps += 1
                self._pending = 0
            return
        self._pending = 0
        self.p[2] += self.alpha * r
        self.v[2] += self.beta / dt * r

    def rollback(self, n):
        """The last n ToF samples turned out to be false (frozen sensor): go back to before them, IMU only since."""
        if self.sitting or len(self.hist) < n:
            return
        z, v, self.bias, self.surf = self.hist[-n][:4]
        for *_, a, dt in self.hist[-n:]:
            v += (a - self.bias) * dt
            z += v * dt
        self.p[2], self.v[2] = z, v
        self._restart(0.2, 0.05)

    def shift_z(self, d):
        """Move the height origin by d (an absolute reference was seen); nothing relative changes."""
        self.p[2] += d
        self.surf += d
        self.x[0] += d
        self.hist = [(q[0] + d, *q[1:3], q[3] + d, *q[4:]) for q in self.hist]
        self.sf = [s + d for s in self.sf]

    def step(self, acc, meas, R, dt):
        self.v_raw = None                              # unfiltered flow velocity of this step (None = no flow)
        h = None if meas["tof"] is None else meas["tof"] * R[2, 2]
        self.hist = (self.hist + [(self.p[2], self.v[2], self.bias, self.surf, float(np.clip(acc[2], -self.ACC_DOWN, self.ACC_UP)), dt)])[-60:]
        acc = np.array([np.clip(acc[0], -self.ACC_XY, self.ACC_XY), np.clip(acc[1], -self.ACC_XY, self.ACC_XY),
                        np.clip(acc[2], -self.ACC_DOWN, self.ACC_UP)])
        if not self.sitting and self._rest(h):       # touched down (pad, robot or floor): same rule as at take-off
            self.sitting, self._valid, self.n_low = True, 0, 0
            self.n_rest += 1
        if self.sitting:                              # still on the robot (or bouncing on it): no free integration
            self._valid = self._valid + 1 if (h is not None and h > self.h_lift) else 0
            if h is not None:
                if abs(h + self.surf - self.p[2]) > 0.15:       # the beam slid off the edge of the back
                    self.surf = self.p[2] - h
                    self.jumps += 1
                self.p[2] = h + self.surf
            if self._valid < self.lift_n:
                self.v[:] = 0.0
                self.vref, self.t_fly = 0.0, 0.0
                self.v_rel[:] = 0.0
                if self.over_robot and self.n_rest:            # the walking robot carries us
                    self.v[:2] = self.v_robot
                    self.p[:2] += self.v[:2] * dt
                return self.p.copy(), self.v.copy()
            self.sitting = False
            self.last_h, self.hh = h, []
            self._restart(0.3)
        baro = meas.get("baro")
        self.t_blind = 0.0 if h is not None else self.t_blind + dt
        if baro is not None and h is not None:       # keep the barometer aligned with our height while the ToF works
            self.baro0 = baro - self.p[2] if self.baro0 is None else self.baro0 + 0.005 * (baro - self.p[2] - self.baro0)
        self.v[:2] += acc[:2] * dt
        self.p[:2] += self.v[:2] * dt
        if self.t_blind > 0.3 and self.baro0 is not None and baro is not None:
            # ToF dead in the air: IMU + barometer (2nd-order complementary filter, 1 rad/s), so that at least the
            # vertical speed does not run away
            e = np.clip(baro - self.baro0 - self.p[2], -1.5, 1.5)
            self.bias -= 0.05 * e * dt
            self.v[2] += (acc[2] - self.bias + 1.0 * e) * dt
            self.p[2] += (self.v[2] + 1.6 * e) * dt
            hs = self.height_above_surface()
            if meas["flow_px"] is not None and hs > 0.7:         # the flow sensor is a separate chip: with a rough height
                # it still tells when we stand still. Not lower: an error of 30 cm there multiplies the speed.
                v_xy = R[:2, :2] @ (meas["flow_px"] * FOV / NPIX / dt * hs)
                self.v[:2] += self.k_v * (v_xy - self.v[:2])
            else:
                self.v[:2] *= 1.0 - 1.0 * dt         # whole Flow deck dead: fly level, the drag does the rest
            self._restart(0.3, 0.3)
            self.vref = self.v[2]
            return self.p.copy(), self.v.copy()
        lim = self.h_follow + (0.05 if self.follow else 0.0)
        follow = self.over_robot and self.height_above_surface() < lim
        if follow:
            self._z_follow(h, acc[2] - self.bias, dt)
        else:
            if self.follow:
                self._restart(0.10, 0.02)
            self._z_window(h, acc[2], dt)
        self.follow = follow
        self._slope_net(h, dt)
        if meas["flow_px"] is not None:
            hs = max(self.height_above_surface(), 0.05)
            v_xy = R[:2, :2] @ (meas["flow_px"] * FOV / NPIX / dt * hs)
            self.v_raw = v_xy.copy()
            self.v_rel += self.k_v * (v_xy - self.v_rel)
            if self.over_robot:
                v_xy = v_xy + self.v_robot
            self.v[:2] += self.k_v * (v_xy - self.v[:2])
        if self.imu_check:
            self._imu_check(acc[2], dt)
        return self.p.copy(), self.v.copy()


def make_estimator(kind, start):
    return {"surface": SurfaceAwareEstimator, "surface2": WindowSurfaceEstimator,
            "naive": NaiveEstimator}[kind](start)
