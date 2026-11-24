"""Flow deck v2 model: VL53L1x ToF + PMW3901 optical flow, by ray casting.

Both sensors look straight down (drone body -z) at the SAME surface:
  ToF  -> distance to that surface (floor, a stair, or the robot's back)
  flow -> motion of that surface in the image ~ (v_drone - v_surface) / distance
The firmware turns flow into velocity by multiplying with its own height
estimate, so a wrong height scales the velocity. Constants follow the
Crazyflie firmware (flowdeck_v2: 100 Hz, ToF max ~4 m, flow std ~2 px).
"""
import numpy as np

FLOW_RATE = 100.0
TOF_MAX = 4.0
TOF_MIN = 0.03
FLOW_MIN_H = 0.08          # below this the flow sensor is out of focus
NPIX, FOV = 35.0, np.deg2rad(4.2)   # PMW3901: pixels and field of view (rad) used by the firmware


class FlowDeck:
    def __init__(self, rng, tof_std=0.004, tof_rel=0.01, flow_px_std=2.0):
        self.rng = rng
        self.tof_std, self.tof_rel = tof_std, tof_rel
        self.flow_px_std = flow_px_std

    def measure(self, io, drone, v_robot_xy, dt):
        """Returns dict(tof, flow_px, on_robot) - tof / flow_px are None if invalid."""
        R = drone.R()
        down = -R[:, 2]
        dist, on_robot = io.ray_down(drone.pos, down)
        out = {"tof": None, "flow_px": None, "on_robot": on_robot}
        if dist is None or dist > TOF_MAX or dist < TOF_MIN:
            return out
        out["tof"] = dist + self.rng.normal(0, self.tof_std + self.tof_rel * dist)
        if dist > FLOW_MIN_H:
            v_surf = np.r_[v_robot_xy, 0.0] if on_robot else np.zeros(3)
            v_rel_body = R.T @ (drone.vel - v_surf)
            # pixels per update = v * dt / h * NPIX / FOV
            px = v_rel_body[:2] * dt / dist * NPIX / FOV
            out["flow_px"] = px + self.rng.normal(0, self.flow_px_std * dt * FLOW_RATE / 10, 2)
        return out
