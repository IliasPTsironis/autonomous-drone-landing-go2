"""monte_carlo.py with TEST-ONLY errors of the simulator that the drone's software does not know about.
No frozen file is changed: the errors are put around the v6.7 functions at start-up.

  PERTURB="camtilt=3,flow=1.15" python mc_perturb.py <arguments of monte_carlo.py>

camtilt, camroll [deg]  the camera is mounted this much off from what the software believes
focal   [factor]        the real focal length is this times the calibrated one
stamp   [s]             the capture time of every image is believed to be this much LATER than it was
lat     [s]             extra WiFi latency, with correct time stamps
flow    [factor]        the Flow deck reports this times the real optical flow
tof     [m]             constant error of the laser height
mass    [kg]            extra weight that the firmware does not know (hover thrust stays that of the nominal drone)
thrust  [factor]        weaker motors
mu      [value]         friction between the feet and the pad (normally 0.5-1.0)
att     [deg]           constant levelling error of the IMU, this size, random direction in the body frame. It reaches EVERYTHING
                        that uses the attitude: flight controller, observer, height/velocity estimator, camera.
                        (--tilt-bias reaches only the observer, although a real levelling error also pulls the drone sideways.)
"""
import bisect, os
from dataclasses import replace
import numpy as np

import camera_model, crazyflie_plant, dyn_drone, monte_carlo, run_sim, sensors, sim_scene

KEYS = {"camtilt", "camroll", "focal", "stamp", "lat", "flow", "tof", "mass", "thrust", "mu", "att"}
E = {k: float(v) for k, v in (x.split("=") for x in os.environ.get("PERTURB", "").split(",") if x)}
assert set(E) <= KEYS, f"unknown error in PERTURB: {set(E) - KEYS}"

if "focal" in E:                                   # only the rendered camera changes, camera_matrix() stays nominal
    _bm, _nom = run_sim.build_model, sim_scene.CAM_FOVY
    def build_model(*a, **k):
        sim_scene.CAM_FOVY = float(np.degrees(2 * np.arctan(np.tan(np.radians(_nom) / 2) / E["focal"])))
        try:
            return _bm(*a, **k)
        finally:
            sim_scene.CAM_FOVY = _nom
    run_sim.build_model = build_model

if "camtilt" in E or "camroll" in E:               # the software uses a camera attitude that is off by the mounting error
    a, b = np.radians(E.get("camtilt", 0.0)), np.radians(E.get("camroll", 0.0))
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])     # camera x = right: pitch
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])     # camera y = forward: roll
    _cp = sim_scene.SceneIO.cam_pose
    def cam_pose(self):
        p, R = _cp(self)
        return p, R @ Rx @ Ry
    sim_scene.SceneIO.cam_pose = cam_pose

if "lat" in E:
    _SP = camera_model.StreamParams
    camera_model.StreamParams = lambda **k: _SP(**{"extra_latency_s": 0.015 + E["lat"], **k})

if "stamp" in E:                                   # image of time tc is combined with the drone's position at tc + stamp
    _st = run_sim.LandingMission.step
    def step(self, t, pos, yaw, meas, dt, coarse=()):
        T, P = self.__dict__.setdefault("_hist", ([], []))
        T.append(t); P.append(np.array(pos, float))
        at = lambda s: P[min(max(bisect.bisect_left(T, s - 1e-6), 0), len(T) - 1)]
        def late(tc):
            tb = min(tc + E["stamp"], t)
            return tb, at(tb) - at(tc)
        m, c = [], []
        for tc, p, s in meas:
            tb, d = late(tc); m.append((tb, (p[0] + d[0], p[1] + d[1], p[2] + d[2], p[3]), s))
        for tc, xy in coarse:
            tb, d = late(tc); c.append((tb, np.asarray(xy, float) + d[:2]))
        return _st(self, t, pos, yaw, m, dt, c)
    run_sim.LandingMission.step = step

if "flow" in E or "tof" in E:
    _ms = sensors.FlowDeck.measure
    def measure(self, *a, **k):
        o = _ms(self, *a, **k)
        if o["flow_px"] is not None:
            o["flow_px"] = o["flow_px"] * E.get("flow", 1.0)
        if o["tof"] is not None:
            o["tof"] = max(o["tof"] + E.get("tof", 0.0), 0.0)
        return o
    sensors.FlowDeck.measure = measure

if {"mass", "thrust", "mu", "att"} & set(E):
    _rnd = dyn_drone.CFParams.randomised
    def randomised(self, rng):
        p = _rnd(self, rng)
        return replace(p, m_extra=p.m_extra + E.get("mass", 0.0), thrust_scale=p.thrust_scale * E.get("thrust", 1.0),
                       friction=E.get("mu", p.friction))
    dyn_drone.CFParams.randomised = randomised
    if "mass" in E:
        _FW = crazyflie_plant.FirmwareController
        crazyflie_plant.FirmwareController = lambda p, *a, **k: _FW(replace(p, m_extra=p.m_extra - E["mass"]), *a, **k)

if "att" in E:                                     # estimated attitude = true attitude * small constant rotation (roll, pitch)
    G3 = np.array([0.0, 0.0, 9.81]); PARTS = os.environ.get("ATT_PARTS", "foec")   # flight controller, observer, estimator, camera
    def bias(seed):
        a = np.random.default_rng(seed + 556).uniform(-np.pi, np.pi); m = np.radians(E["att"])
        r, p = m * np.cos(a), m * np.sin(a)
        Rr = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
        Rp = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
        return Rp @ Rr
    B = [np.eye(3)]                                # one flight at a time in each process
    _init = dyn_drone.DynDrone.__init__
    def init(self, *a, **k):
        _init(self, *a, **k)
        B[0] = bias(self._seed)
        phys, true_rpy = self.plant.phys, self.plant.phys.rpy
        def rpy():                                 # read by the firmware
            R = phys.data.xmat[phys.bid].reshape(3, 3) @ B[0]
            return np.array([np.arctan2(R[2, 1], R[2, 2]), np.arcsin(-np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])
        if "f" in PARTS: phys.rpy = rpy
    dyn_drone.DynDrone.__init__ = init
    _dob = dyn_drone.DynDrone._dob
    def dob(self, v, dt):                          # the observer sees the same wrong attitude
        Rt = self.R(); self.R = lambda: Rt @ B[0]
        try:
            return _dob(self, v, dt)
        finally:
            del self.R
    if "o" in PARTS: dyn_drone.DynDrone._dob = dob
    _mk = run_sim.make_estimator
    def make_estimator(*a, **k):
        e = _mk(*a, **k); st = e.step
        def step(acc, meas, R, dt):
            Rb = R @ B[0]
            return st(Rb @ (R.T @ (acc + G3)) - G3, meas, Rb, dt)
        e.step = step
        return e
    if "e" in PARTS: run_sim.make_estimator = make_estimator
    _cp2 = sim_scene.SceneIO.cam_pose
    def cam_pose2(self):
        p, Rc = _cp2(self); Rd = self.d.xmat[self.cf_body].reshape(3, 3)
        return p, Rd @ B[0] @ Rd.T @ Rc
    if "c" in PARTS: sim_scene.SceneIO.cam_pose = cam_pose2

if os.environ.get("KI"):                           # candidate fix: keep an integral term next to the observer
    _LM = run_sim.LandingMission
    run_sim.LandingMission = lambda *a, **k: _LM(*a, **{**k, "ki": float(os.environ["KI"])})

if __name__ == "__main__":
    print("errors:", E or "none", flush=True)
    monte_carlo.main()
