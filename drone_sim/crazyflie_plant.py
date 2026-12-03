"""Loaded Crazyflie = MuJoCo rigid body (cf_physics) + real firmware controller (cf_firmware).

This is what replaces the old kinematic `drone_model.py`. The PC side (vision, IMM,
mission) talks to it exactly as it would talk to the real drone through cflib:
    plant.command(t, v_world, yaw_rate)      # send_velocity_world_setpoint, arrives after radio latency
    plant.stop(t)                            # send_stop_setpoint (motors off)
    plant.advance(t_end)                     # run the 1 kHz firmware + physics up to t_end

The firmware controller needs the drone's OWN state estimate (position/velocity from the
Flow-deck estimator). Pass `estimator=fn(plant, t) -> (pos, vel)`; by default it gets the
truth plus small noise, which is what we use until the Flow-deck estimator is hooked in.
"""
from collections import deque
import numpy as np

from cf_params import CFParams
from cf_physics import CFPhysics, DT
from cf_firmware import FirmwareController


class CrazyfliePlant:
    def __init__(self, p: CFParams = CFParams(), seed=0, radio_latency=0.012,
                 estimator=None, thrust_base="tuned", pad_half=0.11, rim_h=0.0, floor=True, boxes=None):
        self.p = p
        self.phys = CFPhysics(p, pad_half=pad_half, rim_h=rim_h, floor=floor, seed=seed, boxes=boxes)
        self.fw = FirmwareController(p, thrust_base=thrust_base)
        self.rng = np.random.default_rng(seed + 1000)
        self.latency = radio_latency
        self.queue = deque()
        self.t = 0.0
        self.estimator = estimator
        self.armed = False          # motors spinning
        self.log = None

    # ------------------------------------------------------------ set-up
    def reset(self, pos, yaw=0.0, armed=False):
        self.phys.reset(pos, yaw)
        self.fw = FirmwareController(self.p, thrust_base="tuned")
        self.queue.clear()
        self.t = 0.0
        self.armed = armed
        if not armed:
            self.fw.stop()
        else:   # start "already hovering": rotors at hover thrust
            self.phys.F[:] = self.p.mass * 9.81 / 4

    def set_carrier(self, fn):
        self.phys.set_carrier(fn)

    def enable_log(self):
        self.log = {k: [] for k in ("t", "pos", "vel", "rpy", "pwm", "F", "cmd", "on_pad", "ge")}

    # ------------------------------------------------------------ PC -> drone (cflib)
    def command(self, t, v_world, yaw_rate):
        """v_world [m/s], yaw_rate [rad/s, CCW positive]. Arrives after the radio latency."""
        self.queue.append((t + self.latency, "vel", np.asarray(v_world, float).copy(), float(yaw_rate)))

    def stop(self, t):
        self.queue.append((t + self.latency, "stop", None, 0.0))

    # ------------------------------------------------------------ simulation
    def _deliver(self):
        while self.queue and self.queue[0][0] <= self.t + 1e-9:
            _, kind, v, w = self.queue.popleft()
            if kind == "vel":
                self.fw.set_velocity_world(v, np.degrees(w))
                self.armed = True
                self._cmd = v
            else:
                self.fw.stop()
                self.armed = False

    def _estimate(self):
        if self.estimator is not None:
            return self.estimator(self, self.t)
        s = self.phys.state()
        return (s["pos"] + self.rng.normal(0, 0.005, 3),
                s["vel"] + self.rng.normal(0, 0.02, 3))

    def advance(self, t_end):
        self._cmd = getattr(self, "_cmd", np.zeros(3))
        while self.t < t_end - 1e-9:
            self._deliver()
            pos_e, vel_e = self._estimate()
            rpy = self.phys.rpy() + np.radians(self.rng.normal(0, self.p.att_noise_deg, 3))
            gyro, acc = self.phys.imu()
            pwm = self.fw.update(pos_e, vel_e, rpy, gyro, acc, self.phys.v_bat)
            self.phys.step(self.t, pwm)
            self.t += DT
            if self.log is not None and int(round(self.t / DT)) % 10 == 0:
                s = self.phys.state()
                c = self.phys.contact_info()
                L = self.log
                L["t"].append(self.t); L["pos"].append(s["pos"]); L["vel"].append(s["vel"])
                L["rpy"].append(self.phys.rpy()); L["pwm"].append(pwm.copy()); L["F"].append(self.phys.F.copy())
                L["cmd"].append(self._cmd.copy()); L["on_pad"].append(c["on_pad"]); L["ge"].append(self.phys.ge_factor.mean())

    # ------------------------------------------------------------ read-outs for the rest of drone_sim
    def true_state(self):
        s = self.phys.state()
        s["rpy"] = self.phys.rpy()
        return s

    def imu(self):
        return self.phys.imu()

    def contact(self):
        return self.phys.contact_info()

    def get_log(self):
        return {k: np.array(v) for k, v in self.log.items()}
