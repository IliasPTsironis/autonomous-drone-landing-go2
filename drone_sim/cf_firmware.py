"""The real Crazyflie firmware controller, running inside the simulation.

`cffirmware` is the official Python binding of crazyflie-firmware (bitcraze), built
from the C sources with SWIG (see build_cffirmware.sh). What runs here is therefore the
same C code as on the drone:
  controllerPid()            position/velocity PID @100 Hz, attitude PID @500 Hz, rate PID @500 Hz
  powerDistribution()        legacy quad-X mixer
  powerDistributionCap()     thrust capping that keeps attitude authority
Only the battery-compensation step (drivers/motors.c, not part of the binding) is ported
to Python, line for line.

Conventions handled here, so the rest of the simulator never sees them:
  * state.attitude in degrees, pitch NEGATED (legacy CF2 frame, as kalmanCoreExternalizeState does)
  * sensors.gyro in deg/s, body frame
  * setpoint = cflib send_velocity_world_setpoint(vx, vy, vz, yawrate[deg/s])
"""
import math
import numpy as np

try:
    import cffirmware as cf
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "cffirmware not found. Build it once with ./build_cffirmware.sh and make sure "
        "the folder it prints is on PYTHONPATH.") from e

from cf_params import CFParams, G

UINT16_MAX = 65535


class FirmwareController:
    def __init__(self, p: CFParams, thrust_base: str = "tuned"):
        """thrust_base: 'tuned' = posCtlPid.thrustBase set to the hover command of the loaded
        drone (what you would do over cflib); 'default' = firmware default 36000."""
        self.p = p
        cf.controllerPidInit()
        if thrust_base == "tuned":
            hover_cmd = p.mass * G / 4.0 / p.thrust_max_fw * UINT16_MAX
            cf.positionControllerSetThrustBase(int(round(min(hover_cmd, 60000))))
        self.control = cf.control_t()
        self.sp = cf.setpoint_t()
        self.state = cf.state_t()
        self.sens = cf.sensorData_t()
        self.unc = cf.motors_thrust_uncapped_t()
        self.comp = cf.motors_thrust_uncapped_t()
        self.pwm = cf.motors_thrust_pwm_t()
        self.tick = 1
        self.v_supply = 4.2                      # firmware's low-passed battery voltage
        self.motors_on = True
        self.last_pwm = np.zeros(4)
        self.set_velocity_world(np.zeros(3), 0.0)

    # ------------------------------------------------------------ commander
    def set_velocity_world(self, v, yawrate_deg):
        sp = self.sp
        sp.mode.x = cf.modeVelocity
        sp.mode.y = cf.modeVelocity
        sp.mode.z = cf.modeVelocity
        sp.mode.yaw = cf.modeVelocity
        sp.mode.roll = cf.modeDisable
        sp.mode.pitch = cf.modeDisable
        sp.velocity_body = False
        sp.velocity.x, sp.velocity.y, sp.velocity.z = float(v[0]), float(v[1]), float(v[2])
        sp.attitudeRate.yaw = float(yawrate_deg)
        self.motors_on = True

    def stop(self):
        """cflib send_stop_setpoint(): motors off."""
        self.motors_on = False

    # ------------------------------------------------------------ battery compensation (motors.c)
    def _compensate(self, i_thrust, supply):
        p = self.p
        c0, c1, c2, c3 = p.vmotor2thrust
        thrust = (i_thrust / UINT16_MAX) * p.thrust_max_fw
        if supply < 2.0 or thrust < p.thrust_min_fw:
            return 0.0
        pp = -c2 / (3 * c3)
        q = pp ** 3 + (c2 * c1 - 3 * c3 * (c0 - thrust)) / (6 * c3 * c3)
        r = c1 / (3 * c3)
        qrp = math.sqrt(q * q + (r - pp * pp) ** 3)
        v_motor = np.cbrt(q + qrp) + np.cbrt(q - qrp) + pp
        return UINT16_MAX * v_motor / supply

    # ------------------------------------------------------------ one 1 kHz stabilizer step
    def update(self, est_pos, est_vel, rpy, gyro, acc, v_bat):
        """est_pos/est_vel: world frame [m, m/s] from the drone's own estimator.
        rpy [rad] (right-handed), gyro [rad/s] body, acc [m/s^2] body specific force.
        Returns 4 PWM duty cycles in [0, 1]."""
        st, se = self.state, self.sens
        st.position.x, st.position.y, st.position.z = map(float, est_pos)
        st.velocity.x, st.velocity.y, st.velocity.z = map(float, est_vel)
        st.attitude.roll = math.degrees(rpy[0])
        st.attitude.pitch = -math.degrees(rpy[1])      # legacy frame
        st.attitude.yaw = math.degrees(rpy[2])
        se.gyro.x, se.gyro.y, se.gyro.z = (math.degrees(g) for g in gyro)
        se.acc.x, se.acc.y, se.acc.z = (a / G for a in acc)

        if not self.motors_on:
            # commander stop: thrust 0 -> controller resets its integrators
            self.sp.mode.x = self.sp.mode.y = self.sp.mode.z = cf.modeDisable
            self.sp.thrust = 0
        cf.controllerPid(self.control, self.sp, se, st, self.tick)
        self.tick += 1
        if not self.motors_on or self.control.thrust <= 0:
            self.last_pwm = np.zeros(4)
            return self.last_pwm

        cf.powerDistribution(self.control, self.unc)
        self.v_supply += 0.01 * (v_bat - self.v_supply)
        u = self.unc.motors
        c = self.comp.motors
        c.m1, c.m2, c.m3, c.m4 = (int(self._compensate(x, self.v_supply)) for x in (u.m1, u.m2, u.m3, u.m4))
        cf.powerDistributionCap(self.comp, self.pwm)
        m = self.pwm.motors
        self.last_pwm = np.array([m.m1, m.m2, m.m3, m.m4], dtype=float) / UINT16_MAX
        return self.last_pwm
