"""Physical parameters of the loaded Crazyflie 2.1 used by the dynamics model.

Every number is tagged with where it comes from:
  [DS]  Bitcraze datasheet
  [FW]  crazyflie-firmware (platform_defaults_cf2.h / platform_defaults.h)
  [SI]  published system identification (Foerster 2015, ETH Zurich; Bitcraze 2015 thrust table)
  [EST] our estimate - change it once the real part is weighed / measured
Fields marked "randomise" are the ones the Monte Carlo varies.
"""
from dataclasses import dataclass, field, replace
import numpy as np

G = 9.81


@dataclass
class CFParams:
    # ---------------- mass budget ----------------
    m_cf: float = 0.027        # [DS] Crazyflie 2.1 take-off weight, battery included
    m_flow: float = 0.0016     # [DS] Flow deck v2
    m_aideck: float = 0.0044   # [DS] AI deck 1.1
    m_mount: float = 0.0025    # [EST] 3D-printed camera mount + long pin headers
    m_extra: float = 0.0       # anything else (markers, landing feet ...)

    # ---------------- geometry ----------------
    arm: float = 0.046         # [FW] ARM_LENGTH, centre -> motor
    prop_radius: float = 0.0225  # [DS] 45 mm propellers
    foot_z: float = -0.016     # [EST] motor-mount feet below the centre of mass
    flow_z: float = -0.010     # [EST] underside of the Flow deck below the CoM

    # ---------------- motors / battery ----------------
    # Firmware maps the thrust command linearly to Newtons (battery compensation,
    # CONFIG_ENABLE_THRUST_BAT_COMPENSATED) and inverts this cubic to get a PWM ratio.
    # Legacy propellers = plain Crazyflie 2.1 (not 2.1+).
    vmotor2thrust: tuple = (-0.014830744918356092, 0.04724465241828281,
                            -0.01847364358025878, 0.005960923942142)   # [FW]
    thrust_max_fw: float = 0.12        # [FW] THRUST_MAX, N per motor (command scale)
    thrust_min_fw: float = 0.012817578393224994  # [FW] THRUST_MIN
    thrust2torque: float = 0.007350862856566459  # [FW] legacy props, yaw torque / thrust [m]
    idle_thrust: int = 7000            # [FW] CONFIG_MOTORS_DEFAULT_IDLE_THRUST
    v_bat_rest: float = 3.95           # [EST] randomise 3.75-4.10 (battery state)
    r_sag: float = 1.14                # [SI] V per N of total thrust (Bitcraze 2015 table:
                                       #      4.01 V at 0 N -> 3.30 V at 0.57 N)
    thrust_scale: float = 1.0          # randomise 0.95-1.05 (motor/prop wear)
    tau_motor: float = 0.030           # [EST] first-order motor+prop time constant, randomise 0.02-0.05

    # ---------------- aerodynamics ----------------
    kf: float = 2.88e-8                # [SI] thrust = kf * omega^2 (only used for rotor drag)
    k_drag_xy: float = 9.1785e-7       # [SI] rotor drag, N / (m/s) / (sum of rotor rad/s)
    k_drag_z: float = 10.311e-7        # [SI]
    ground_effect: bool = True
    ge_max: float = 1.25               # cap of the Cheeseman-Bennett factor
    wind_sigma: float = 0.0            # m/s, std of an Ornstein-Uhlenbeck gust (0 = still lab air)
    wind_tau: float = 1.5              # s, gust correlation time

    # ---------------- contact ----------------
    friction: float = 0.8              # [EST] plastic feet on printed pad, randomise 0.5-1.0

    # ---------------- IMU (BMI088) ----------------
    gyro_noise: float = 0.002          # rad/s per sample at 1 kHz [EST]
    gyro_bias_sigma: float = 0.003     # rad/s, constant per episode [EST]
    acc_noise: float = 0.05            # m/s^2 per sample [EST]
    att_noise_deg: float = 0.3         # attitude estimate error fed to the controller [EST]

    @property
    def mass(self) -> float:
        return self.m_cf + self.m_flow + self.m_aideck + self.m_mount + self.m_extra

    @property
    def inertia(self) -> np.ndarray:
        # Foerster's identified inertia of the bare 27 g vehicle, scaled with mass
        # (the decks sit on the axis of symmetry, so the shape barely changes).
        base = np.array([1.657171e-5, 1.6655602e-5, 2.9261652e-5])
        return base * self.mass / 0.027

    def thrust_from_vmotor(self, v):
        c0, c1, c2, c3 = self.vmotor2thrust
        return c0 + c1 * v + c2 * v * v + c3 * v * v * v

    def randomised(self, rng: np.random.Generator) -> "CFParams":
        return replace(
            self,
            v_bat_rest=rng.uniform(3.75, 4.10),
            thrust_scale=rng.uniform(0.95, 1.05),
            tau_motor=rng.uniform(0.02, 0.05),
            friction=rng.uniform(0.5, 1.0),
            m_mount=self.m_mount * rng.uniform(0.8, 1.3),
        )


def motor_positions(arm: float) -> np.ndarray:
    """Body-frame rotor positions in firmware order m1..m4 (x forward, y left, z up).
    Derived from powerDistributionForceTorque(): m1 front-right, m2 back-right,
    m3 back-left, m4 front-left."""
    a = arm / np.sqrt(2.0)
    return np.array([[a, -a, 0.0], [-a, -a, 0.0], [-a, a, 0.0], [a, a, 0.0]])


# reaction-torque sign about +z for each motor (m2, m4 give +z, see the yaw part of the mixer)
YAW_SIGN = np.array([-1.0, 1.0, -1.0, 1.0])
