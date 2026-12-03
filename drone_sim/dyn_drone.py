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
    def step(self, v_cmd, v_est, dt, yaw_rate=0.0):
        v_cmd = np.array(v_cmd, float)[:3]
        n = np.linalg.norm(v_cmd[:2])
        if n > self.v_max:
            v_cmd[:2] *= self.v_max / n
        v_cmd[2] = np.clip(v_cmd[2], -self.vz_max, self.vz_max)
        self._v_est = np.array(v_est, float)[:3]
        if not self.stopped:
            self.plant.command(self.t, v_cmd, float(np.clip(yaw_rate, -self.yaw_rate_max, self.yaw_rate_max)))
        self.idle(dt)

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
