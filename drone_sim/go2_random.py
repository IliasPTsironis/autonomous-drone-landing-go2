"""Random motion of the GO2 (kinematic stand-in for the RL policy).

The robot receives a random command (v_x, v_y, w_z) in its own frame that
changes every few seconds, sometimes it stops. Its real velocity follows the
command with a lag (the robot cannot change speed instantly). Near the arena
border it turns back towards the centre. While walking the back sways a bit
and the terrain may add a slow tilt (the level-back policy keeps it < 15 deg).
"""
import numpy as np
from sim_scene import ground_height


def quat_from_rpy(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy,
                     sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy])


class RandomGO2:
    def __init__(self, rng, arena=5.0, v_max=0.3, wz_max=0.6, tilt_max_deg=5.0,
                 stop_prob=0.2, hold=(1.5, 4.0), tau=0.4, start=None,
                 residual_tilt=0.3):
        self.rng = rng
        self.half = arena / 2
        self.v_max, self.wz_max = v_max, wz_max
        self.tilt_max = np.deg2rad(tilt_max_deg)
        self.stop_prob, self.hold, self.tau = stop_prob, hold, tau
        self.pos = np.array(start if start is not None else rng.uniform(-1.5, 1.5, 2), float)
        self.yaw = rng.uniform(-np.pi, np.pi)
        self.v_body = np.zeros(2)     # actual (v_x, v_y) in robot frame
        self.wz = 0.0
        self.cmd = np.zeros(3)
        self.t_next = 0.0
        self.phase = 0.0
        self.terrain = np.zeros(2)       # slow roll / pitch from terrain
        self.ground = ground_height(*self.pos)   # smoothed ground under the body
        self.stair_tilt = np.zeros(2)            # residual tilt on stairs (level policy)
        self.residual = residual_tilt
        self.terrain_target = np.zeros(2)
        self.t = 0.0

    def _new_command(self):
        if self.rng.random() < self.stop_prob:
            self.cmd = np.zeros(3)
        else:
            self.cmd = np.array([self.rng.uniform(0.3, 1.0) * self.v_max,
                                 self.rng.uniform(-0.3, 0.3) * self.v_max,
                                 self.rng.uniform(-1, 1) * self.wz_max])
        self.t_next = self.t + self.rng.uniform(*self.hold)
        self.terrain_target = self.rng.uniform(-1, 1, 2) * self.tilt_max

    def step(self, dt):
        self.t += dt
        if self.t >= self.t_next:
            self._new_command()
        cmd = self.cmd.copy()
        # Stay inside the arena: steer towards the centre near the border.
        margin = 0.7
        if np.any(np.abs(self.pos) > self.half - margin):
            to_c = np.arctan2(-self.pos[1], -self.pos[0])
            err = np.angle(np.exp(1j * (to_c - self.yaw)))
            cmd[2] = np.clip(2.0 * err, -self.wz_max, self.wz_max)
            cmd[0] = max(cmd[0], 0.5 * self.v_max) if abs(err) < 1.0 else 0.05
            cmd[1] = 0.0
        a = dt / self.tau
        self.v_body += a * (cmd[:2] - self.v_body)
        self.wz += a * (cmd[2] - self.wz)
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        v_world = np.array([c * self.v_body[0] - s * self.v_body[1],
                            s * self.v_body[0] + c * self.v_body[1]])
        self.pos += v_world * dt
        self.pos = np.clip(self.pos, -self.half + 0.2, self.half - 0.2)
        self.yaw += self.wz * dt
        self.terrain += (dt / 2.0) * (self.terrain_target - self.terrain)
        speed = np.linalg.norm(self.v_body) + 0.2 * abs(self.wz)
        moving = min(1.0, speed / 0.05)
        self.phase += 2 * np.pi * 2.0 * dt * moving   # 2 Hz trot
        # Body height follows the ground under the four feet; the level-back
        # policy cancels most of the stair slope, `residual` of it remains.
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        L, W = 0.19, 0.09
        g = {k: ground_height(self.pos[0] + c * dx - s * dy, self.pos[1] + s * dx + c * dy)
             for k, (dx, dy) in {"FL": (L, W), "FR": (L, -W), "RL": (-L, W), "RR": (-L, -W)}.items()}
        g_mean = np.mean(list(g.values()))
        self.ground += min(1.0, dt / 0.25) * (g_mean - self.ground)
        pitch = -np.arctan2(0.5 * (g["FL"] + g["FR"] - g["RL"] - g["RR"]), 2 * L)
        roll = np.arctan2(0.5 * (g["FL"] + g["RL"] - g["FR"] - g["RR"]), 2 * W)
        target = self.residual * np.array([roll, pitch])
        self.stair_tilt += min(1.0, dt / 0.2) * (target - self.stair_tilt)
        self.v_world = v_world
        return self.pose(moving)

    def pose(self, moving=0.0):
        sway_r = moving * np.deg2rad(2.0) * np.sin(self.phase)
        sway_p = moving * np.deg2rad(1.5) * np.sin(2 * self.phase)
        roll = self.terrain[0] + self.stair_tilt[0] + sway_r
        pitch = self.terrain[1] + self.stair_tilt[1] + sway_p
        z = self.ground + 0.27 + moving * 0.008 * np.sin(2 * self.phase)
        quat = quat_from_rpy(roll, pitch, self.yaw)
        # Visual trot: diagonal pairs FL+RR and FR+RL in opposite phase.
        legs = np.array([0, 0.9, -1.8] * 4, float)
        for i, off in enumerate([0, np.pi, np.pi, 0]):     # FL, FR, RL, RR (qpos order)
            ph = self.phase + off
            lift = moving * max(0.0, np.sin(ph))
            legs[3 * i + 1] += moving * 0.25 * np.cos(ph) - 0.3 * lift
            legs[3 * i + 2] += 0.6 * lift
        return np.array([self.pos[0], self.pos[1], z]), quat, legs, np.rad2deg(np.hypot(roll, pitch))
