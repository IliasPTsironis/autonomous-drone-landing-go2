"""Rigid-body dynamics of the loaded Crazyflie in MuJoCo.

The drone is a free body pushed by 4 rotor forces (first-order motor lag, battery sag,
rotor drag, ground effect). The GO2 landing pad is a free body whose pose and velocity
are *imposed* every step from the GO2 recording, so friction carries the drone along
exactly as a real moving platform would, while the drone cannot push the 15 kg robot.

Units: SI, world frame z up. Body frame x forward, y left, z up.
"""
import numpy as np
import mujoco

from cf_params import CFParams, G, motor_positions, YAW_SIGN

DT = 0.001  # physics step = firmware main loop (1 kHz)


def _xml(p: CFParams, pad_half: float, pad_thick: float, rim_h: float, floor: bool, boxes=None) -> str:
    a = p.arm / np.sqrt(2.0)
    I = p.inertia
    mu = p.friction
    rim = ""
    if rim_h > 0:
        t = 0.004
        for name, pos, size in [
            ("rim_f", (pad_half - t, 0, rim_h / 2), (t, pad_half, rim_h / 2)),
            ("rim_b", (-pad_half + t, 0, rim_h / 2), (t, pad_half, rim_h / 2)),
            ("rim_l", (0, pad_half - t, rim_h / 2), (pad_half, t, rim_h / 2)),
            ("rim_r", (0, -pad_half + t, rim_h / 2), (pad_half, t, rim_h / 2)),
        ]:
            rim += (f'<geom name="{name}" class="padg" type="box" pos="{pos[0]} {pos[1]} {pos[2] + pad_thick / 2}" '
                    f'size="{size[0]} {size[1]} {size[2]}" friction="{mu} 0.005 0.0001" rgba=".3 .3 .3 1"/>')
    feet = "".join(
        f'<geom name="foot{i}" class="cfg" type="sphere" size="0.003" pos="{x} {y} {p.foot_z + 0.003}" '
        f'friction="{mu} 0.005 0.0001" mass="0"/>'
        for i, (x, y) in enumerate([(a, -a), (-a, -a), (-a, a), (a, a)], 1))
    floor_geom = ('<geom name="floor" type="plane" size="50 50 0.1" friction="0.8 0.005 0.0001" contype="1" conaffinity="1"/>'
                  if floor else "")
    for i, (cx, cy, sx, sy, top) in enumerate(boxes if boxes is not None else []):
        floor_geom += (f'<geom name="terrain{i}" type="box" pos="{cx} {cy} {top / 2}" size="{sx} {sy} {top / 2}" '
                       f'friction="0.8 0.005 0.0001" contype="1" conaffinity="1"/>')
    return f"""
<mujoco model="cf_dyn">
  <option timestep="{DT}" gravity="0 0 {-G}" integrator="implicitfast"
          cone="elliptic" impratio="10"/>
  <default>
    <geom solref="0.004 1" solimp="0.95 0.99 0.001" condim="4"/>
    <default class="padg"><geom contype="2" conaffinity="2"/></default>
    <default class="cfg"><geom contype="3" conaffinity="3"/></default>
  </default>
  <worldbody>
    {floor_geom}
    <body name="pad" pos="0 0 -5">
      <freejoint name="pad_free"/>
      <inertial pos="0 0 0" mass="15" diaginertia="0.1 0.3 0.3"/>
      <geom name="pad" class="padg" type="box" size="{pad_half} {pad_half} {pad_thick / 2}"
            friction="{mu} 0.005 0.0001" rgba=".9 .9 .9 1"/>
      {rim}
    </body>
    <body name="cf" pos="0 0 0.05">
      <freejoint name="cf_free"/>
      <inertial pos="0 0 0" mass="{p.mass}" diaginertia="{I[0]} {I[1]} {I[2]}"/>
      <geom name="cf_body" class="cfg" type="box" size="0.017 0.017 0.005" mass="0" rgba=".2 .2 .2 1"/>
      <geom name="cf_flow" class="cfg" type="box" size="0.0105 0.014 0.002" pos="0 0 {p.flow_z + 0.002}" mass="0"/>
      {feet}
      <site name="imu" pos="0 0 0"/>
    </body>
  </worldbody>
  <sensor>
    <accelerometer name="acc" site="imu"/>
    <gyro name="gyro" site="imu"/>
  </sensor>
</mujoco>"""


class CFPhysics:
    def __init__(self, p: CFParams = CFParams(), pad_half=0.11, pad_thick=0.01, rim_h=0.0,
                 floor=True, seed=0, boxes=None):
        self.p = p
        self.model = mujoco.MjModel.from_xml_string(_xml(p, pad_half, pad_thick, rim_h, floor, boxes))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.bid = self.model.body("cf").id
        self.pad_bid = self.model.body("pad").id
        self.pad_qadr = self.model.joint("pad_free").qposadr[0]
        self.pad_vadr = self.model.joint("pad_free").dofadr[0]
        self.cf_qadr = self.model.joint("cf_free").qposadr[0]
        self.cf_vadr = self.model.joint("cf_free").dofadr[0]
        self.pad_top = pad_thick / 2
        self.r_mot = motor_positions(p.arm)
        self.F = np.zeros(4)                    # current rotor forces [N]
        self.wind = np.zeros(3)
        self.gyro_bias = self.rng.normal(0, p.gyro_bias_sigma, 3)
        self.carrier = None                     # callable t -> (pos, quat_wxyz, v_world, w_body)
        self.ge_factor = np.ones(4)
        self.v_bat = p.v_bat_rest
        self._cf_geoms = set(i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == self.bid)
        self._pad_geoms = set(i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == self.pad_bid)

    # ------------------------------------------------------------------ set-up
    def reset(self, pos, yaw=0.0, vel=(0, 0, 0)):
        mujoco.mj_resetData(self.model, self.data)
        q = self.cf_qadr
        self.data.qpos[q:q + 3] = pos
        self.data.qpos[q + 3:q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qvel[self.cf_vadr:self.cf_vadr + 3] = vel
        self.F[:] = 0
        self.wind[:] = 0
        self._apply_carrier(0.0)
        mujoco.mj_forward(self.model, self.data)

    def set_carrier(self, fn):
        """fn(t) -> (pad_centre_pos, quat_wxyz, lin_vel_world, ang_vel_body). None hides the pad."""
        self.carrier = fn

    def _apply_carrier(self, t):
        q, v = self.pad_qadr, self.pad_vadr
        if self.carrier is None:
            self.data.qpos[q:q + 7] = [0, 0, -5, 1, 0, 0, 0]
            self.data.qvel[v:v + 6] = 0
            return
        pos, quat, vw, wb = self.carrier(t)
        self.data.qpos[q:q + 3] = pos
        self.data.qpos[q + 3:q + 7] = quat
        self.data.qvel[v:v + 3] = vw
        self.data.qvel[v + 3:v + 6] = wb

    # ------------------------------------------------------------------ motors
    def _motor_force_limit(self):
        """Physical per-motor force at 100 % PWM for the current (sagging) battery voltage."""
        return max(self.p.thrust_from_vmotor(self.v_bat), 0.0) * self.p.thrust_scale

    def pwm_to_force(self, pwm_ratio):
        """PWM ratio (0..1) -> steady-state rotor force, using the same cubic as the firmware."""
        pwm_ratio = np.asarray(pwm_ratio, float)
        v = np.clip(pwm_ratio, 0, 1) * self.v_bat
        f = self.p.thrust_from_vmotor(v) * self.p.thrust_scale
        f[pwm_ratio <= 0] = 0.0
        return np.maximum(f, 0.0)

    def _ground_effect(self, R, pos):
        if not self.p.ground_effect:
            return np.ones(4)
        out = np.ones(4)
        down = -R[:, 2]
        geomid = np.zeros(1, dtype=np.int32)
        for i, r in enumerate(self.r_mot):
            start = pos + R @ r
            d = mujoco.mj_ray(self.model, self.data, start, down, None, 1, self.bid, geomid)
            if d > 0:
                x = self.p.prop_radius / (4.0 * max(d, 1e-3))
                out[i] = min(1.0 / max(1.0 - x * x, 1e-3), self.p.ge_max) if x < 1 else self.p.ge_max
        return out

    # ------------------------------------------------------------------ main step
    def step(self, t, pwm_ratio):
        """Advance one 1 ms step. pwm_ratio: 4 motor duty cycles in [0, 1] (m1..m4)."""
        p, d = self.p, self.data
        # battery sags with total thrust (previous step's value is good enough)
        self.v_bat = p.v_bat_rest - p.r_sag * self.F.sum()
        f_cmd = self.pwm_to_force(pwm_ratio)
        alpha = 1.0 - np.exp(-DT / p.tau_motor)
        self.F += alpha * (f_cmd - self.F)

        R = d.xmat[self.bid].reshape(3, 3).copy()
        pos = d.xpos[self.bid].copy()
        self.ge_factor = self._ground_effect(R, pos)
        Fr = self.F * self.ge_factor

        # gusts: Ornstein-Uhlenbeck air velocity
        if p.wind_sigma > 0:
            a = DT / p.wind_tau
            self.wind += -a * self.wind + p.wind_sigma * np.sqrt(2 * a) * self.rng.normal(size=3)

        v_world = d.qvel[self.cf_vadr:self.cf_vadr + 3].copy()
        v_body = R.T @ (v_world - self.wind)
        omega_sum = np.sqrt(np.maximum(self.F, 0) / p.kf).sum()
        drag_b = -omega_sum * np.array([p.k_drag_xy, p.k_drag_xy, p.k_drag_z]) * v_body

        f_b = np.array([0.0, 0.0, Fr.sum()]) + drag_b
        # r x (0, 0, F) = (r_y F, -r_x F, 0), summed over rotors; plus rotor reaction torque
        tau_b = np.array([(self.r_mot[:, 1] * Fr).sum(), -(self.r_mot[:, 0] * Fr).sum(),
                          (YAW_SIGN * p.thrust2torque * self.F).sum()])

        d.xfrc_applied[self.bid, :3] = R @ f_b
        d.xfrc_applied[self.bid, 3:] = R @ tau_b
        self._apply_carrier(t)
        mujoco.mj_step(self.model, d)

    # ------------------------------------------------------------------ read-outs
    def state(self):
        d = self.data
        q, v = self.cf_qadr, self.cf_vadr
        pos = d.qpos[q:q + 3].copy()
        quat = d.qpos[q + 3:q + 7].copy()
        vel = d.qvel[v:v + 3].copy()
        w_b = d.qvel[v + 3:v + 6].copy()           # free joint: angular velocity in body frame
        R = d.xmat[self.bid].reshape(3, 3).copy()
        return dict(pos=pos, quat=quat, vel=vel, omega=w_b, R=R)

    def rpy(self):
        R = self.data.xmat[self.bid].reshape(3, 3)
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arcsin(-np.clip(R[2, 0], -1, 1))
        yaw = np.arctan2(R[1, 0], R[0, 0])
        return np.array([roll, pitch, yaw])

    def imu(self):
        """Gyro [rad/s] and accelerometer [m/s^2, specific force] in the body frame, with noise."""
        p = self.p
        acc = self.data.sensor("acc").data.copy() + self.rng.normal(0, p.acc_noise, 3)
        gyro = self.data.sensor("gyro").data.copy() + self.gyro_bias + self.rng.normal(0, p.gyro_noise, 3)
        return gyro, acc

    def contact_info(self):
        """Which surfaces the drone touches and the total normal force on it."""
        d = self.data
        on_pad = on_floor = False
        fn = 0.0
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 in self._cf_geoms or g2 in self._cf_geoms:
                other = g2 if g1 in self._cf_geoms else g1
                mujoco.mj_contactForce(self.model, d, i, f6)
                fn += abs(f6[0])
                if other in self._pad_geoms:
                    on_pad = True
                else:
                    on_floor = True
        return dict(on_pad=on_pad, on_floor=on_floor, normal_force=fn)

    def pad_state(self):
        d = self.data
        q, v = self.pad_qadr, self.pad_vadr
        return dict(pos=d.qpos[q:q + 3].copy(), quat=d.qpos[q + 3:q + 7].copy(),
                    vel=d.qvel[v:v + 3].copy(), R=d.xmat[self.pad_bid].reshape(3, 3).copy(),
                    top=self.pad_top)
