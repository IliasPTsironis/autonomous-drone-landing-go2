"""Drop-in replacement for drone_model.SimDrone backed by the physics + real firmware
(crazyflie_plant.CrazyfliePlant). Same attributes and methods that run_sim / sensors /
estimator use: pos, vel, acc, yaw, step(), imu_acc(), R(), quat(), attitude().

What changes for the rest of the simulator:
  * the drone has to TILT to accelerate (camera and Flow deck tilt with it),
  * the firmware's PID cascade (1 kHz / 500 Hz / 100 Hz) closes the loops, using the
    drone's own velocity estimate that run_sim passes to step(),
  * setpoints reach the drone after the radio latency,
  * touchdown is a real contact with the walking pad (friction, bounce), see run_sim.
"""
import numpy as np

from cf_params import CFParams, G
from crazyflie_plant import CrazyfliePlant


dt_hover = 0.0033


class PadCarrier:
    """Pad motion for the physics world, refreshed by run_sim every 10 ms from the GO2
    pose; between refreshes the position is extrapolated with the pad velocity."""

    def __init__(self, thick=0.01):
        self.thick = thick
        self.t = None
        self.pos = np.array([0.0, 0.0, -5.0])
        self.R = np.eye(3)
        self.v = np.zeros(3)
        self.w_b = np.zeros(3)

    def update(self, t, top_pos, R):
        top_pos, R = np.asarray(top_pos, float), np.asarray(R, float)
        if self.t is not None and t > self.t:
            dt = t - self.t
            self.v = (top_pos - self._top) / dt
            W = self.R.T @ (R - self.R) / dt
            self.w_b = 0.5 * np.array([W[2, 1] - W[1, 2], W[0, 2] - W[2, 0], W[1, 0] - W[0, 1]])
        self._top = top_pos.copy()
        self.t, self.R = t, R.copy()
        self.pos = top_pos - R[:, 2] * self.thick / 2

    def __call__(self, t):
        from go2_carrier import R_to_quat
        dt = 0.0 if self.t is None else min(max(t - self.t, 0.0), 0.02)
        return self.pos + self.v * dt, R_to_quat(self.R), self.v, self.w_b


class DynDrone:
    def __init__(self, rng, start, seed=0, boxes=None, pad_half=0.14, randomise=True,
                 v_max=1.0, vz_max=0.5, wind_sigma=0.3, radio_latency=0.012):
        p = CFParams()
        if randomise:
            p = p.randomised(np.random.default_rng(seed + 7919))   # own stream: does not shift the scenario
        p.wind_sigma = wind_sigma
        self.params = p
        self._seed = seed
        self.v_max, self.vz_max = v_max, vz_max          # PC-side command limits (as in SimDrone)
        self.yaw_rate_max = 1.5
        self._v_est = np.zeros(3)
        self.plant = CrazyfliePlant(p, seed=seed, radio_latency=radio_latency, boxes=boxes,
                                    pad_half=pad_half, estimator=lambda pl, t: (np.zeros(3), self._v_est))
        self.carrier = PadCarrier()
        self.plant.set_carrier(self.carrier)
        self.plant.reset(np.asarray(start, float), yaw=0.0, armed=False)
        self.t = 0.0
        self.stopped = False
        self.radio_ok, self.t_radio, self.link_loss = True, 0.0, "firmware"      # fault injection, see step()
        self._h, self._last_vz = None, 0.0
        self._descent, self.exit = None, None
        self._td, self._h_low, self._hover, self._n_light, self._sup = 0, 1.0, None, 0, 0.0

    # ---------------------------------------------------------------- state
    @property
    def pos(self):
        return self.plant.phys.state()["pos"]

    @property
    def vel(self):
        return self.plant.phys.state()["vel"]

    @property
    def acc(self):
        gyro, acc_b = self.plant.phys.imu()
        return self.R() @ acc_b + np.array([0.0, 0.0, -G])

    @property
    def yaw(self):
        return float(self.plant.phys.rpy()[2])

    def R(self):
        return self.plant.phys.state()["R"]

    def quat(self):
        return self.plant.phys.state()["quat"]

    def attitude(self):
        r, p, _ = self.plant.phys.rpy()
        return r, p

    # ---------------------------------------------------------------- control
    # Disturbance observer (v6.7, 26/12) = the predictor + parameter update of adaptive control:
    #   v^' = g tan(tilt) + d^ + 1.6 w (v - v^)       v = raw flow velocity, relative to the surface below
    #   d^' = w^2 (v - v^),   |d^| <= d_max           (projection)
    # Over the walking robot d^ holds the wind drag, the acceleration of the back and the levelling error of the IMU:
    # everything the velocity loop has to fight. -gain d^ / KV is added to the command, and v^ (no lag) replaces the
    # low-passed flow velocity (80 ms lag, which left the loop with a damping ratio of 0.07).
    KV = G * np.radians(25.0)                          # m/s^2 per m/s of the firmware velocity loop (PID_VEL_X_KP = 25 deg)
    dob_gain, dob_w, dob_max, tilt_bias_sd = 0.0, 12.0, 1.0, 0.0
    _vh = None

    def dob_reset(self):
        self._vh = None

    def _dob(self, v, dt):
        """v: raw (unfiltered) flow velocity relative to the surface below, or None if the flow is invalid (then the
        observer only predicts). Returns (command correction, lag-free velocity for the loop)."""
        R = self.R()
        if self._vh is None:
            if v is None:
                return np.zeros(2), None
            self._vh, self._dh = v.copy(), np.zeros(2)
            self._tb = np.random.default_rng(self._seed + 556).normal(0, np.radians(self.tilt_bias_sd), 2)
        w = self.dob_w
        r = np.zeros(2) if v is None else np.clip(v - self._vh, -0.3, 0.3)
        self._vh = self._vh + dt * (G * (R[:2, 2] / max(R[2, 2], 0.5) + self._tb) + self._dh + 1.6 * w * r)
        self._dh = self._dh + dt * w * w * r
        m = np.linalg.norm(self._dh)
        if m > self.dob_max:
            self._dh *= self.dob_max / m
        return -self.dob_gain / self.KV * self._dh, self._vh

    def step(self, v_cmd, v_est, dt, yaw_rate=0.0, rel_raw=False):
        v_cmd = np.array(v_cmd, float)[:3]
        v_est = np.array(v_est, float)[:3]
        if self.dob_gain > 0 and rel_raw is not False:         # False: not over the robot
            dv, vh = self._dob(rel_raw, dt)
            v_cmd[:2] += dv
            if vh is not None:
                v_est[:2] = vh
        elif self.dob_gain > 0:
            self.dob_reset()
        n = np.linalg.norm(v_cmd[:2])
        if n > self.v_max:
            v_cmd[:2] *= self.v_max / n
        v_cmd[2] = np.clip(v_cmd[2], -self.vz_max, self.vz_max)
        self._v_est = np.array(v_est, float)[:3]
        if self.radio_ok:
            self.t_radio = self.t
            self._last_vz = float(v_cmd[2])
        elif not self.stopped:
            # No packets from the PC. "firmware": what crazyflie-firmware does by itself (supervisor.c): after 0.5 s
            # it levels out and keeps the last vertical speed, after 2 s the motors STOP. "onboard": our small app on
            # the drone takes over after 0.4 s: hover, then a slow descent on the Flow deck, cut at touchdown.
            age, yaw_rate = self.t - self.t_radio, 0.0
            if self.link_loss == "firmware":
                v_cmd = np.array([0.0, 0.0, self._last_vz])
                if age > 2.0:
                    self.stop_motors()
            elif age > 0.4:
                h = self._h
                if self._descent is None:
                    from safety import Descent
                    self._descent = Descent()
                if age < 3.5:                          # near the robot: leave it first, in the direction the PC sent last
                    u = np.zeros(2) if self.exit is None else 0.45 * self.exit
                    v_cmd = np.array([u[0], u[1], 0.4 if h is not None and h < 0.8 and self.exit is not None else 0.0])
                else:
                    vz = self._descent(self.t, h, v_blind=-0.15)
                    v_cmd = np.r_[self._descent.sideways(self.t, self.exit), vz]
                self._td = self._td + 1 if not self._descent.blocked and ((h is None and self._h_low < 0.06) or (h is not None and h < 0.03)) else 0
                # already standing on something when the link died (or down after the descent): motors off
                if self._td >= 10 or (age > 3.5 and h is None and self._h_low < 0.15 and self.on_ground()):
                    self.stop_motors()
        if not self.stopped:
            self.plant.command(self.t, v_cmd, float(np.clip(yaw_rate, -self.yaw_rate_max, self.yaw_rate_max)))
        self._watch()
        self.idle(dt)

    def _watch(self):
        th = self.thrust()
        if self._h is not None:
            self._h_low = self._h
            if self._h > 0.3:                          # learn the hover thrust in flight (tau 3 s)
                self._hover = th if self._hover is None else self._hover + dt_hover * (th - self._hover)
        if self._hover is not None:                        # force that is not ours: measured - expected acceleration
            r = float(np.clip(self.imu_acc()[2], -5, 5)) - G * (th / self._hover - 1.0)
            self._sup += 0.05 * (r - self._sup)
        self._n_light = self._n_light + 1 if self._sup > 0.4 and th < 0.97 * self._hover else 0

    def thrust(self):
        """The firmware's collective thrust command (log variable controller.cmd_thrust)."""
        return float(self.plant.fw.control.thrust)

    def on_ground(self):
        """Land detector that needs no height sensor (as in PX4): the thrust is below hover, so we
        should be accelerating downwards; if for 0.4 s we are not, the floor (or its air cushion, < 5 cm) holds us."""
        return self._n_light >= 40

    def idle(self, dt):
        """Advance the physics without a new setpoint (after touchdown)."""
        self.t += dt
        self.plant.advance(self.t)

    def stop_motors(self):
        """send_stop_setpoint(): what the PC sends once touchdown is detected."""
        if not self.stopped:
            self.plant.stop(self.t)
            self.stopped = True

    def imu_acc(self):
        """Accelerometer rotated to the world frame, gravity removed (what estimator.py expects)."""
        gyro, acc_b = self.plant.imu()
        return self.R() @ acc_b + np.array([0.0, 0.0, -G])

    def contact(self):
        return self.plant.contact()
