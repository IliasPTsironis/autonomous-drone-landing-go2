"""drone_sim v4 (25/11/2026). The Crazyflie (Flow deck + AI deck) takes off
from the GO2, flies around freely for a random time while the GO2 walks its
route of checkpoints over the stairs, then climbs to 2.3 m, turns around
itself until the neural detector finds the GO2, approaches it and lands on it
while it moves. No Lighthouse, no communication with the robot.

Examples
  python run_sim.py --video landing.mp4 --plot landing.png
  python run_sim.py --episodes 20 --estimator naive
  python run_sim.py --episodes 20 --go2-speed 0.4 --json results.json
"""
import argparse
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np

from drone_model import SimDrone
from estimator import make_estimator
from go2_random import RandomGO2
from go2_replay import ReplayGO2
from mission import LandingMission
from sensors import FlowDeck
from sim_scene import CAM_FOVY, CAM_H, CAM_OFFSET, CAM_W, PAD_SIZE, SceneIO, build_model, ground_height
from vision import PadDetector, degrade

DT = 0.01            # simulation step = Flow deck rate (100 Hz)
CAM_FPS = 15
LATENCY = 0.10       # AI deck -> WiFi -> PC -> command back (s)
CF_BOTTOM = 0.02
SUCCESS_XY = 0.05


def pick_waypoint(rng, arena, start, dist):
    """Task waypoint `dist` m from the take-off point, inside the arena."""
    lim = arena / 2 - 0.7
    for _ in range(100):
        a = rng.uniform(-np.pi, np.pi)
        w = start + dist * np.array([np.cos(a), np.sin(a)])
        if np.all(np.abs(w) < lim):
            return w
    return np.clip(start, -lim, lim)


class Detector:
    """The trained GO2 detector (train_detector.py), run on the PC like the ArUco."""

    def __init__(self, path, thr=0.6):
        import torch
        from train_detector import GO2Net, decode
        ck = torch.load(path, map_location="cpu")
        self.net = GO2Net(ck.get("width", 1.0))
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.torch, self.decode, self.thr = torch, decode, thr
        from sim_scene import camera_matrix
        self.K = camera_matrix()

    def __call__(self, gray):
        x = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        with self.torch.no_grad():
            d = self.decode(self.net(self.torch.from_numpy(x[None, None])), self.thr)[0]
        if d is None:
            return None
        u, v = d[1] * CAM_W, d[2] * CAM_H
        self.last_px = (u, v)
        ray = np.array([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], 1.0])
        return ray / np.linalg.norm(ray) * d[3], d[0]          # OpenCV camera frame, score


def run_episode(model, args, seed, video=None, detector=None, rec=None):
    rng = np.random.default_rng(seed)
    io = SceneIO(model)
    cam_r = mujoco.Renderer(model, CAM_H, CAM_W)
    det = PadDetector()
    lab_light = getattr(args, "lab_light", "normal")
    if lab_light != "normal":
        import lab_scene
        lab_rng = np.random.default_rng(seed + 991)
        lab_scene.set_light(model, lab_light, lab_rng)
    if rec is not None:
        go2 = ReplayGO2(rec, rng)          # the trained policy, recorded with real physics
    else:
        half = args.arena / 2 - 1.0
        start_xy = None
        while start_xy is None or np.all(np.abs(start_xy) < 1.6):      # start on flat ground
            start_xy = rng.uniform(-half, half, 2)
        go2 = RandomGO2(rng, arena=args.arena, v_max=args.go2_speed, tilt_max_deg=args.go2_tilt,
                        residual_tilt=args.residual_tilt, mode=args.go2_mode,
                        max_angle_deg=args.max_angle, start=start_xy)
    go2.t_next = 2.0                       # the robot waits while the drone takes off
    pos0, quat0, legs0, _ = go2.pose()
    io.set_go2(pos0, quat0, legs0)
    io.forward()
    pad0, _ = io.pad_pose()
    start = pad0[:2].copy()                # odometry origin = take-off point on the robot
    cf_mode = args.dynamics == "cf"
    if cf_mode:
        # physics + real firmware: the drone rests on the pad (feet 1.6 cm below its centre)
        import sim_scene
        from dyn_drone import DynDrone
        drone = DynDrone(rng, [pad0[0], pad0[1], pad0[2] + 0.0165], seed=seed,
                         boxes=list(sim_scene.STAIRS), pad_half=PAD_SIZE / 2, wind_sigma=args.wind,
                         randomise=not args.no_randomise)
        drone.carrier.update(0.0, pad0, io.pad_pose()[1])
        assert args.dob == 0 or args.estimator == "surface2", "--dob needs --estimators surface2"
        drone.dob_gain, drone.dob_w, drone.tilt_bias_sd = args.dob, args.dob_w, args.tilt_bias
        res_cf = {"mass_g": round(1e3 * drone.params.mass, 1)}
    else:
        drone = SimDrone(rng, [pad0[0], pad0[1], pad0[2] + CF_BOTTOM])
    est = make_estimator(args.estimator, [0.0, 0.0, CF_BOTTOM])
    est.slope_wait = args.slope_wait
    est.imu_check = not args.no_imu_check
    flow = FlowDeck(rng)
    lim = args.arena / 2 - 0.7
    free_time = float(rng.uniform(*args.free_time))
    # Heights in the odometry frame are measured from the take-off pad.
    mission = LandingMission(free_time=free_time, bounds=[-lim - start, lim - start], rng=rng,
                             cruise_h=args.cruise_h, scan_h=args.scan_h - pad0[2],
                             guidance=args.guidance, imm_q_scale=args.imm_q_scale, trail=args.trail, lost_timeout=args.lost_timeout,
                             pos_lead=args.pos_lead, ghost_guard=args.ghost_guard,
                             ki=1e-6 if args.dob > 0.01 else 0.6)

    vid_r, writer, free = None, None, None
    if video:
        import imageio
        vid_r = mujoco.Renderer(model, 720, 1280)
        writer = imageio.get_writer(video, fps=25, quality=7, macro_block_size=8)
        free = mujoco.MjvCamera()
        free.type = mujoco.mjtCamera.mjCAMERA_FREE
        free.distance, free.elevation, free.azimuth = 5.0, -35, 90
        free.lookat[:] = [0, 0, 0.4]
        import os as _os
        from video_overlay import Overlay, conditions
        ov = Overlay(conditions(args))
        VF = float(_os.environ.get("VIDEO_FREE_SPEED", "1"))
        dg = None
        if args.video_diag:
            from video_diag import Diag
            dg = Diag(args.video_diag)
        last_hit = None

    saf, t_frame_ok = None, 0.0
    if args.safety and cf_mode:
        from safety import Safety, ToFCheck
        tof_check = ToFCheck()
        saf = Safety(t_budget=args.t_budget)
    fault = None                                     # (kind, start, end): fault injection
    if args.fault:
        kind, *w = args.fault.split("@")
        t0 = float(w[0].split(":")[0]) if w else mission.free_time + float(np.random.default_rng(seed + 77).uniform(2.0, 25.0))
        dur = float(w[0].split(":")[1]) if w and ":" in w[0] else 1e9
        fault = (kind, t0, t0 + dur)
        res_fault = {"fault": kind, "t_fault": round(t0, 1)}
        if cf_mode:
            drone.link_loss = args.link_loss
    v_before, cut_floor = 0.0, None

    pending = []
    pending_c = []          # detector hits waiting for the latency
    realistic_cam = args.camera == "realistic"
    if realistic_cam:
        # step 3: AI deck exposure/blur/noise + WiFi streaming with random latency and drops
        from camera_model import CameraParams, ImageDegrader, StreamParams, StreamPipeline
        cam_rng = np.random.default_rng(seed + 4243)
        pipe = StreamPipeline(StreamParams(transfer_s=args.cam_transfer), cam_rng)
        degr = ImageDegrader(CameraParams(fovy_deg=CAM_FOVY, exposure_s=args.cam_exposure), cam_rng)
    last_yaw_rate = 0.0
    t_prev_frame, T_ema = None, None
    log = {k: [] for k in ("t", "robot", "kf", "drone", "est", "state", "pred_err", "z_err")}
    res = {"seed": int(seed), "estimator": args.estimator, "result": "timeout", "dynamics": args.dynamics}
    if cf_mode:
        res.update(res_cf)
    if fault:
        res.update(res_fault)
    t_cut = None
    prev_state, last_diag = None, None
    trace = []
    t, t_cam, t_vid, t_end = 0.0, 0.0, 0.0, None
    last_img, last_corners, tilt, rel_on_pad = None, None, 0.0, None
    pad_p, pad_R = io.pad_pose()
    v_est = np.zeros(3)
    est_pos = est.p.copy()

    while t < args.max_time:
        # 1) world
        pos, quat, legs, tilt = go2.step(DT)
        if getattr(go2, "ended", False):
            # The recording ran out (the GO2 fell in record_go2.py): a landing
            # after this moment would be on a fallen / frozen robot.
            if res["result"] != "landed":
                res.update(result="go2_fell" if go2.fell else "recording_end", t_land=round(t, 2))
            break
        landed = res.get("touchdown", False) if cf_mode else res["result"] == "landed"
        if landed and not cf_mode:
            pad_p, pad_R = io.pad_pose()
            drone.pos = pad_p + pad_R @ rel_on_pad
            drone.acc[:] = 0
        io.set_go2(pos, quat, legs)
        io.set_drone(drone.pos, drone.quat())
        io.forward()
        if cf_mode:
            drone.carrier.update(t, *io.pad_pose())

        # 2) Flow deck + IMU -> drone's own estimate (odometry frame)
        if not landed:
            meas = flow.measure(io, drone, go2.v_world, DT)
            F_on = fault is not None and fault[1] <= t < fault[2]
            if F_on and fault[0] == "tof":
                meas["tof"] = None                                       # laser dead, flow camera alive
            if F_on and fault[0] == "flowdeck":
                meas["tof"], meas["flow_px"] = None, None                # whole deck dead (loose connector)
            if F_on and fault[0] == "tofstuck":
                meas["tof"] = 1.2                                        # sensor frozen on one value
            if saf is not None:
                was_dead = tof_check.dead
                meas["tof"] = tof_check(meas["tof"])
                if tof_check.dead and not was_dead and hasattr(est, "rollback"):
                    est.rollback(tof_check.n + 1)
            drone._h = None if meas["tof"] is None else meas["tof"] * drone.R()[2, 2]
            drone.radio_ok = not (F_on and fault[0] == "radio")
            est_pos, v_est = est.step(drone.imu_acc(), meas, drone.R(), DT)

        # 3) AI deck frame
        cam_due = (t >= t_cam) if not realistic_cam else (not landed and pipe.tick(t))
        dropped = False
        if cam_due and fault is not None and fault[0] == "camera" and fault[1] <= t < fault[2]:
            cam_due = False                                              # WiFi stream dead
        if cam_due and realistic_cam:
            _, t_arr, dropped = pipe._pending
            t_frame_ok = t if dropped is False else t_frame_ok
            if t_prev_frame is not None and not args.fixed_windows:       # frame period, for the TRACK windows
                T_ema = (t - t_prev_frame) if T_ema is None else T_ema + 0.1 * (t - t_prev_frame - T_ema)
                mission.T_frame = T_ema
            t_prev_frame = t
            res["frames"] = res.get("frames", 0) + 1
            res["frames_dropped"] = res.get("frames_dropped", 0) + int(dropped)
        if cam_due and not landed and not dropped:
            if not realistic_cam:
                t_cam += 1.0 / CAM_FPS
                t_arr = t + LATENCY
            cam_r.update_scene(io.d, camera="cf_aideck")
            for f in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION, mujoco.mjtRndFlag.mjRND_SKYBOX):
                cam_r.scene.flags[f] = 0
            if lab_light == "side":
                cam_r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
            if realistic_cam:
                w_b = drone.plant.phys.state()["omega"] if cf_mode else np.array([0.0, 0.0, last_yaw_rate])
                _, cam_Rw = io.cam_pose()
                w_cv = np.diag([1.0, -1.0, -1.0]) @ (cam_Rw.T @ (drone.R() @ w_b))   # MuJoCo -> OpenCV camera frame
                gray = degr(cam_r.render(), w_cv)
                if lab_light != "normal":
                    gray = lab_scene.camera_light_noise(gray, lab_light, lab_rng)
            else:
                gray = degrade(cam_r.render(), rng)
            corners, p_cv, R_cv, which = det.detect(gray)
            last_img, last_corners = gray, corners
            if p_cv is not None:
                _, cam_R = io.cam_pose()                       # attitude from the IMU
                cam_p_est = est_pos + drone.R() @ CAM_OFFSET   # position from odometry
                p_odom, yaw = det.to_frame(p_cv, R_cv, cam_p_est, cam_R)
                sigma = (0.004 + 0.008 * p_cv[2]) if which == "big" else (0.003 + 0.02 * p_cv[2])
                pending.append((t_arr, t, (*p_odom, yaw), sigma))
            elif detector is not None and mission.state in ("SCAN", "APPROACH", "REACQUIRE"):
                hit = detector(gray)
                if hit is not None:
                    _, cam_R = io.cam_pose()
                    cam_p_est = est_pos + drone.R() @ CAM_OFFSET
                    p_odom = cam_p_est + cam_R @ (np.diag([1.0, -1.0, -1.0]) @ hit[0])
                    pending_c.append((t_arr, t, p_odom[:2]))
                    res["detector_hits"] = res.get("detector_hits", 0) + 1
                    true_xy = io.pad_pose()[0][:2] - drone.pos[:2] + est_pos[:2]
                    if writer is not None:
                        last_hit = (t, *detector.last_px, float(np.linalg.norm(p_odom[:2] - true_xy)) < 0.8)
                    res.setdefault("det_err_m", []).append(round(float(np.linalg.norm(p_odom[:2] - true_xy)), 2))

        # 4) decision + control
        arrived = [(tc, p, s) for (ta, tc, p, s) in pending if ta <= t]
        pending = [x for x in pending if x[0] > t]
        if not landed:
            prev_state = mission.state
            arrived_c = [(tc, p) for (ta, tc, p) in pending_c if ta <= t]
            pending_c = [x for x in pending_c if x[0] > t]
            v_cmd, yaw_rate = mission.step(t, est_pos, drone.yaw, arrived, DT, arrived_c)
            if arrived and mission.state == "TRACK" and mission.kf.ready and hasattr(est, "shift_z") \
                    and abs(mission.kf.z) > args.relief:
                # height reference: the pad was at z = 0 at take-off and the terrain relief is limited,
                # so a pad "seen" beyond +-relief means our own height has drifted: move the origin.
                dz = float(np.clip(mission.kf.z, -args.relief, args.relief)) - mission.kf.z
                est.shift_z(dz)
                mission.kf.z += dz
                est_pos = est.p.copy()
                pending = [(a, b, (p[0], p[1], p[2] + dz, p[3]), s) for (a, b, p, s) in pending]
                res["z_refs"] = res.get("z_refs", 0) + 1
            if saf is not None:
                was = saf.mode
                v_cmd, yaw_rate, cut = saf.step(t, v_cmd, yaw_rate, mission, est_pos, drone._h, drone.R()[2, 2], t_frame_ok,
                                                impact=float(np.linalg.norm(drone.imu_acc())) > 12.0,
                                                on_ground=drone.on_ground(), support=drone._sup)
                if was != saf.mode and "safety_reason" not in res:
                    res["safety_reason"], res["t_safety"] = saf.reason, round(t, 2)
                if cut and not drone.stopped:
                    drone.stop_motors()
                    res["t_motors_off"] = round(t, 2)
                if drone.radio_ok:
                    drone.exit = saf.exit
            last_yaw_rate = yaw_rate
            if mission.state == "SCAN" and prev_state == "FREE":
                res["robot_dist_at_scan"] = round(float(np.linalg.norm(pad_p[:2] - drone.pos[:2])), 2)
            # Tell the estimator whether the Flow deck is looking at the robot.
            # (fix 02/12) close above the pad the camera is out for ~1 s by geometry; the old 1.0 s
            # window then declared "not over the robot" right before touchdown and switched the
            # velocity loop from robot-relative to absolute. Keep the hint while the ToF still sees
            # a surface less than 0.5 m below in the landing states.
            near_pad = mission.state in ("TRACK", "BLIND", "GOAROUND") and est.height_above_surface() < 0.5
            if mission.kf.ready and t - mission.t_last_meas < (2.5 if near_pad else 1.0):
                pr, v_r = mission.kf.predict(t)
                over = np.max(np.abs(pr[:2] - est_pos[:2])) < PAD_SIZE / 2 + 0.03
                est.robot_hint(over, v_r)
            else:
                est.robot_hint(False, np.zeros(2))
            if est.surface_aware and est.over_robot and mission.state in ("TRACK", "BLIND"):
                # Above the robot the flow only sees RELATIVE motion: close the
                # velocity loop in the robot frame (command minus the robot's
                # predicted velocity vs. flow velocity), so odometry drift and
                # errors in the robot-velocity estimate cannot enter the loop.
                v_ctrl = v_cmd - np.r_[mission.v_ff, 0.0]
                v_meas = np.r_[est.v_rel, v_est[2]]
                if args.dob > 0 and cf_mode:
                    drone.step(v_ctrl, v_meas, DT, yaw_rate, rel_raw=est.v_raw)
                else:
                    drone.step(v_ctrl, v_meas, DT, yaw_rate)
            else:
                drone.step(v_cmd, v_est, DT, yaw_rate)
        elif cf_mode:
            if t_cut is not None and t >= t_cut:
                drone.stop_motors()          # send_stop_setpoint after the touchdown is detected
            drone.idle(DT)                   # the physics goes on: does it stay on the walking robot?

        pad_p, pad_R = io.pad_pose()
        if not landed:
            log["z_err"].append(abs(est_pos[2] - (drone.pos[2] - pad0[2])))   # odometry z is relative to the take-off pad
        if mission.kf.ready and not landed and mission.state in ("TRACK", "BLIND"):
            # prediction error in the RELATIVE frame (odometry drift removed)
            pr, _ = mission.kf.predict(t)
            rel_est = pr[:2] - est_pos[:2]
            rel_true = pad_p[:2] - drone.pos[:2]
            log["pred_err"].append(float(np.linalg.norm(rel_est - rel_true)))

        # diagnostics of the final descent: believed vs true pad-relative position
        if not landed and mission.kf.ready and mission.state in ("TRACK", "BLIND"):
            pr_d, _ = mission.kf.predict(t)
            e_bel = pr_d[:2] - est_pos[:2]
            e_true = pad_p[:2] - drone.pos[:2]
            h_true = float(drone.pos[2] - pad_p[2])
            if mission.state == "BLIND" and prev_state != "BLIND":
                res.setdefault("blind_entries", []).append(dict(
                    h_cm=round(100 * h_true, 1), lost_s=round(t - mission.t_last_meas, 2),
                    err_bel_cm=round(100 * float(np.linalg.norm(e_bel)), 1),
                    err_true_cm=round(100 * float(np.linalg.norm(e_true)), 1),
                    bel_minus_true_cm=round(100 * float(np.linalg.norm(e_bel - e_true)), 1)))
            last_diag = (e_bel, e_true, h_true, t - mission.t_last_meas)
            if mission.state == "BLIND" and prev_state != "BLIND":
                res["blind_xy_pad"] = [round(100 * float(v), 1) for q in (e_bel, e_true) for v in -(pad_R[:2, :2].T @ q)]
            if args.trace:
                v_rel_true = (drone.vel[:2] - np.asarray(go2.v_world)[:2])
                trace.append([t, h_true, *e_bel, *e_true, *est.v_rel, *v_rel_true,
                              float(meas["flow_px"] is not None), float(est.over_robot),
                              float(meas["on_robot"]), ["TRACK", "BLIND"].index(mission.state)])
        prev_state = mission.state

        # 5) touchdown?
        if cf_mode:
            c = drone.contact()
            if not (c["on_floor"] or c["on_pad"]):
                v_before = float(np.linalg.norm(drone.vel - (drone.carrier.v if np.linalg.norm(drone.pos - pad_p) < 0.3 else 0.0)))
            rel = pad_R.T @ (drone.pos - pad_p)
            if not landed and res["result"] == "timeout":
                if saf is not None and saf.mode in ("DOWN", "CUT") or drone.stopped or not drone.radio_ok:
                    pass                              # ends on the floor or on top of something: judged below
                elif c["on_pad"] and mission.state in ("TRACK", "BLIND") \
                        and not mission.confirm_touchdown(t, est_pos):
                    pass                              # v5: off-centre contact -> go around, motors stay on
                elif c["on_pad"] and mission.state in ("TRACK", "BLIND"):
                    v_rel = drone.vel - drone.carrier.v
                    ok = max(abs(rel[0]), abs(rel[1])) < SUCCESS_XY
                    res.update(result="landed" if ok else "missed_pad", touchdown=True, t_land=round(t, 2),
                               offset_cm=round(100 * float(np.hypot(rel[0], rel[1])), 1),
                               rel_speed_xy=round(float(np.linalg.norm(v_rel[:2])), 3),
                               vz=round(float(v_rel[2]), 3), robot_tilt_deg=round(float(tilt), 1),
                               robot_speed=round(float(np.linalg.norm(go2.v_world)), 2),
                               robot_ground=round(float(go2.ground), 2),
                               drone_tilt_deg=round(float(np.degrees(np.arccos(np.clip(drone.R()[2, 2], -1, 1)))), 1))
                    t_cut = t + args.cut_delay
                    t_end = t + args.hold_time
                    # diagnostics: where the guidance thought it was when the feet touched
                    pr_td, _ = mission.kf.predict(t) if mission.kf.ready else (np.full(3, np.nan), None)
                    if last_diag is not None:
                        res["td_xy_pad_bel_true"] = [round(100 * float(v), 1) for q in last_diag[:2] for v in -(pad_R[:2, :2].T @ q)]
                        res["td_bel_minus_true_cm"] = round(100 * float(np.linalg.norm(last_diag[0] - last_diag[1])), 1)
                    res.update(td_state=mission.state, td_since_meas_s=round(t - mission.t_last_meas, 2),
                               td_err_believed_cm=round(100 * float(np.linalg.norm(pr_td[:2] - est_pos[:2])), 1),
                               td_rel_xy_pad_cm=[round(100 * float(rel[0]), 1), round(100 * float(rel[1]), 1)])
                elif c["on_pad"] and mission.state not in ("TAKEOFF",) and t > 3.0:
                    res["pad_bumps"] = res.get("pad_bumps", 0) + 1
                elif c["on_floor"] and mission.state != "TAKEOFF":
                    # touched the floor / a step without being asked to: the motors are cut at once
                    res.update(result="hit_ground", t_land=round(t, 2), impact_v=round(v_before, 2),
                               impact_tilt_deg=round(float(np.degrees(np.arccos(np.clip(drone.R()[2, 2], -1, 1)))), 0))
                    break
                if (saf is not None and saf.mode in ("DOWN", "CUT")) or drone.stopped or not drone.radio_ok:
                    if (c["on_floor"] or c["on_pad"]) and (cut_floor is None or v_before > res["impact_v"] + 0.05):
                        cut_floor = t if cut_floor is None else cut_floor        # hardest of all contacts
                        res.update(impact_v=round(v_before, 2), impact_on="robot" if c["on_pad"] else "floor",
                                   impact_tilt_deg=round(float(np.degrees(np.arccos(np.clip(drone.R()[2, 2], -1, 1)))), 0))
                    if cut_floor is not None and t - cut_floor > (1.5 if drone.stopped else 6.0):
                        up = drone.R()[2, 2] > 0.9
                        ok = res["impact_v"] < 1.0 and res["impact_tilt_deg"] < 30 and up and drone.stopped
                        res.update(result="safe_landed" if ok else "hit_ground", t_land=round(cut_floor, 2), upright=bool(up))
                        break
            elif landed:
                off = max(abs(rel[0]), abs(rel[1])) > PAD_SIZE / 2 or c["on_floor"]
                if off:
                    res.update(stayed_on_pad=False, t_slid=round(t - res["t_land"], 2))
                    if res["result"] == "landed":
                        res["result"] = "slid_off"
                    break
                res["slip_cm"] = round(100 * float(np.hypot(rel[0], rel[1])) - res["offset_cm"], 1)
        elif not landed and res["result"] == "timeout" and mission.state in ("TRACK", "BLIND"):
            rel = pad_R.T @ (drone.pos - pad_p)
            if rel[2] - CF_BOTTOM <= 0.0 and abs(rel[0]) < PAD_SIZE / 2 + 0.05 and abs(rel[1]) < PAD_SIZE / 2 + 0.05:
                v_rel = drone.vel - np.r_[go2.v_world, 0.0]
                ok = max(abs(rel[0]), abs(rel[1])) < SUCCESS_XY and np.linalg.norm(v_rel[:2]) < 0.35
                res.update(result="landed" if ok else "missed_pad", t_land=round(t, 2),
                           offset_cm=round(100 * float(np.hypot(rel[0], rel[1])), 1),
                           rel_speed_xy=round(float(np.linalg.norm(v_rel[:2])), 3),
                           vz=round(float(drone.vel[2]), 3), robot_tilt_deg=round(float(tilt), 1),
                           robot_speed=round(float(np.linalg.norm(go2.v_world)), 2),
                           robot_ground=round(float(go2.ground), 2))
                rel_on_pad = np.array([rel[0], rel[1], CF_BOTTOM])
                t_end = t + 2.0
                if not ok:
                    break
            elif drone.pos[2] < ground_height(*drone.pos[:2]) + 0.02 and mission.state != "TAKEOFF":
                res.update(result="hit_ground", t_land=round(t, 2))
                break

        if int(round(t / DT)) % 5 == 0:
            log["t"].append(round(t, 2))
            log["robot"].append(pad_p[:2].round(4).tolist())
            if mission.kf.ready:
                # tracker estimate mapped to the world through the odometry error
                k = mission.kf.x[:2] - est_pos[:2] + drone.pos[:2]
                log["kf"].append(k.round(4).tolist())
            else:
                log["kf"].append(None)
            log["drone"].append(drone.pos.round(4).tolist())
            log["est"].append(est_pos.round(4).tolist())
            log["state"].append(mission.state if not landed else "LANDED")

        if writer is not None and t >= t_vid:
            t_vid += (VF if (not landed and mission.state == "FREE") else 1) / 25 if dg is None else \
                (1 if landed else dg.speed(mission.state)) / 25
            mid = 0.5 * (pad_p + drone.pos)
            free.lookat[:] = free.lookat + 0.08 * (mid - free.lookat)
            free.azimuth += 0.15
            if dg is not None:                       # closer when the drone is near the robot
                want = float(np.clip(1.6 + 1.1 * np.linalg.norm(drone.pos - pad_p), 1.9, 5.0))
                free.distance += 0.05 * (want - free.distance)
            vid_r.update_scene(io.d, camera=free)
            for f in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):  # video: no shadow acne on the terrain
                vid_r.scene.flags[f] = 0
            frame = vid_r.render().copy()
            inset = None
            if last_img is not None:
                inset = cv2.cvtColor(last_img, cv2.COLOR_GRAY2RGB)
                if last_corners is not None:
                    cv2.polylines(inset, [last_corners.reshape(4, 2).astype(np.int32)], True, (0, 255, 0), 2)
            st = "LANDED" if landed else mission.state
            if dg is not None:
                hit = last_hit if last_hit is not None and t - last_hit[0] < 0.5 and not landed else None
                if hit is not None and inset is not None:
                    cv2.circle(inset, (int(hit[1]), int(hit[2])), 16, (0, 255, 0) if hit[3] else (255, 60, 60), 3)
                dg.draw(frame, t, st, float(drone.pos[2]), float(est_pos[2] + pad0[2]), t - mission.t_last_meas,
                        mission.t_first_seen is not None, mission.n_lost, inset, None if hit is None else hit[1:],
                        res.get("td_rel_xy_pad_cm") if landed else None)
            else:
              ov.draw(frame, t, st, drone.pos, drone.R(), float(np.linalg.norm(go2.v_world)), float(tilt), pad_p,
                    res.get("offset_cm") if landed else None, inset, VF if st == "FREE" else 1)
            writer.append_data(frame)

        t += DT
        if t_end is not None and t >= t_end:
            break

    if writer is not None:
        writer.close()
    if args.trace:
        np.save(args.trace, np.array(trace))
    if cf_mode and res.get("touchdown") and "stayed_on_pad" not in res:
        res["stayed_on_pad"] = t_end is not None and t >= t_end - 1e-6
    res["t_first_seen"] = None if mission.t_first_seen is None else round(mission.t_first_seen, 2)
    if mission.t_search_start is not None:
        res["t_search_start"] = round(mission.t_search_start, 2)
        if mission.t_first_seen is not None:
            res["search_s"] = round(mission.t_first_seen - mission.t_search_start, 2)
            if "t_land" in res:
                res["detect_to_land_s"] = round(res["t_land"] - mission.t_first_seen, 2)
    res["n_lost"] = mission.n_lost
    res["n_ghosts"], res["n_out"] = mission.n_ghosts, mission.n_out
    if saf is not None:
        res["safety"] = saf.counts
    for k in ("n_rest", "n_slope_fix", "n_imu_clamp"):
        if hasattr(est, k):
            res[k] = getattr(est, k)
    res["n_commit_lost"] = mission.n_commit_lost
    res["guidance"] = args.guidance
    if args.guidance == "v5":
        res["go_arounds"] = mission.n_goaround
        res["gate_hold_s"] = round(mission.n_gate_holds * DT, 1)
        res["align_timeouts"] = mission.n_align_timeouts
    res["free_time_s"] = round(mission.free_time, 1)
    res["full_turns_without_robot"] = mission.n_scans
    if mission.t_first_coarse is not None:
        res["t_first_detector"] = round(mission.t_first_coarse, 2)
    if "det_err_m" in res:
        res["det_err_m_median"] = float(np.median(res.pop("det_err_m")))
    res["max_z_err_cm"] = round(100 * float(np.max(log["z_err"])), 1) if log["z_err"] else None
    res["surface_jumps"] = int(est.jumps)
    if log["pred_err"]:
        res["pred_err_cm_mean"] = round(100 * float(np.mean(log["pred_err"])), 1)
    return res, log


def load_recording(path):
    if not path:
        return None
    r = np.load(path)
    return {k: r[k] for k in ("qpos", "vel", "cmd", "tilt", "dt", "boxes")}


def plot_log(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = np.array(log["robot"]); d = np.array(log["drone"]); e = np.array(log["est"]); t = np.array(log["t"])
    kf = np.array([k if k is not None else [np.nan, np.nan] for k in log["kf"]])
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(r[:, 0], r[:, 1], "k-", lw=2, label="GO2 (real)")
    ax[0].plot(kf[:, 0], kf[:, 1], "C1--", label="GO2 (IMM estimate)")
    ax[0].plot(d[:, 0], d[:, 1], "C0-", lw=1, label="drone")
    ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_title("Top view (m)")
    ax[1].plot(t, d[:, 2], "C0", label="drone z (true)")
    ax[1].plot(t, e[:, 2], "C3--", label="drone z (estimated)")
    colors = {"TAKEOFF": "0.9", "FREE": "C9", "SCAN": "C2", "APPROACH": "C6", "TRACK": "C1", "BLIND": "C3", "REACQUIRE": "C4", "LANDED": "C7"}
    for i in range(len(t) - 1):
        ax[1].axvspan(t[i], t[i + 1], color=colors[log["state"][i]], alpha=0.15, lw=0)
    for s, c in colors.items():
        ax[1].plot([], [], color=c, alpha=0.4, lw=8, label=s)
    ax[1].set_xlabel("t (s)"); ax[1].legend(fontsize=8); ax[1].set_title("Height and phase")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def make_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", default=os.path.expanduser("~/thesis/mujoco_menagerie"))
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--video-diag", default=None, metavar="TITLE", help="diagnostic overlay (video_diag.py) instead of the presentation one")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--arena", type=float, default=8.0)
    ap.add_argument("--estimator", choices=["surface", "surface2", "naive"], default="surface")
    ap.add_argument("--go2-speed", type=float, default=0.4, help="max GO2 speed (m/s)")
    ap.add_argument("--go2-tilt", type=float, default=2.0, help="slow random back tilt (deg)")
    ap.add_argument("--residual-tilt", type=float, default=0.3,
                    help="share of the stair slope the level policy does NOT cancel")
    ap.add_argument("--cruise-h", type=float, default=1.0, help="height above the take-off pad in the FREE phase (m)")
    ap.add_argument("--free-time", type=float, nargs=2, default=[15.0, 40.0],
                    help="the FREE phase lasts a random time in this range (s)")
    ap.add_argument("--scan-h", type=float, default=2.3, help="scan height above the floor (m)")
    ap.add_argument("--cam-tilt", type=float, default=25.0, help="AI-deck camera pitch forward from straight down (deg)")
    ap.add_argument("--go2-mode", choices=["nature", "route", "random"], default="nature",
                    help="nature: checkpoints on the rough terrain; route: legs over the single pyramid")
    ap.add_argument("--terrain", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "nature10.npy"),
                    help="rough terrain .npy (terrain/nature_terrain.py); 'pyramid' for the single pyramid")
    ap.add_argument("--terrain-env", type=int, default=-1,
                    help="which terrain of the .npy; -1 = a different one every episode (seed)")
    ap.add_argument("--max-angle", type=float, default=45.0, help="route: max angle to the step face (deg)")
    ap.add_argument("--go2-recording", default=None,
                    help="recording .npz from record_go2.py: replay the trained GO2 policy (and its terrain)")
    _det = os.path.join(os.path.dirname(os.path.abspath(__file__)), "detector_v3.pt")
    ap.add_argument("--detector", default=_det if os.path.exists(_det) else None,
                    help="CNN detector for long-range GO2 detection (default: detector_v3.pt next to this script)")
    ap.add_argument("--ghost-guard", action="store_true",
                    help="ignore detector targets outside the area and give up targets without an ArUco")
    ap.add_argument("--det-thr", type=float, default=0.6, help="detector confidence threshold")
    ap.add_argument("--no-detector", dest="detector", action="store_const", const=None, default=argparse.SUPPRESS,
                    help="ArUco only, no CNN (ablation)")
    ap.add_argument("--max-time", type=float, default=180.0)
    ap.add_argument("--dynamics", choices=["kin", "cf"], default="kin",
                    help="kin: old kinematic drone; cf: MuJoCo physics + real Crazyflie firmware (drone_dyn)")
    ap.add_argument("--wind", type=float, default=0.3, help="cf: std of the gusts (m/s)")
    ap.add_argument("--dob", type=float, default=0.0, help="disturbance observer gain over the robot (0 = v6.5, 0.8 = on; replaces the I term)")
    ap.add_argument("--dob-w", type=float, default=12.0)
    ap.add_argument("--tilt-bias", type=float, default=0.0, help="cf: std of the constant attitude error (deg) seen by the observer")
    ap.add_argument("--trace", default=None, help="debug: save the final-approach trace (.npy)")
    ap.add_argument("--lost-timeout", type=float, default=0.8, help="TRACK: marker lost this long (s) -> REACQUIRE (climb and search)")
    ap.add_argument("--trail", type=float, default=0.0, help="TRACK: aim this far (m) behind the pad centre while descending, so the marker stays in view; 0 = off")
    ap.add_argument("--imm-q-scale", type=float, default=1.0,
                    help="step 7: factor on the IMM process noise (T1: 0.1-0.2 = consistent covariance)")
    ap.add_argument("--pos-lead", type=float, default=None,
                    help="prediction lead of the position target (s); default = old 0.05, 0 removes the forward landing bias")
    ap.add_argument("--no-imu-check", action="store_true", help="height estimator: without the IMU check of the vertical speed (v6.2)")
    ap.add_argument("--slope-wait", type=int, default=0, help="height estimator: samples before a fast climb seen by the ToF is believed (0 = v6.1)")
    ap.add_argument("--safety", action="store_true", help="safety layer (safety.py)")
    ap.add_argument("--t-budget", type=float, default=165.0, help="safety: land by itself after this flight time (s)")
    ap.add_argument("--fault", default=None, metavar="KIND[@START[:DURATION]]",
                    help="fault injection: camera | radio | tof | tofstuck (laser only) | flowdeck (laser and flow), at a random time of the search / landing or at START")
    ap.add_argument("--link-loss", choices=["firmware", "onboard"], default="firmware",
                    help="what the drone does alone when the radio is lost: stock firmware (motors off after 2 s) or our onboard landing")
    ap.add_argument("--fixed-windows", action="store_true",
                    help="old fixed 0.4 / 0.3 s confirmation windows instead of windows that follow the camera frame rate")
    ap.add_argument("--lab-floor", default=None, help="lab look: plain|tiles|carpet|stripes|wood|terrazzo|hex")
    ap.add_argument("--lab-light", default="normal", help="lab look: normal|dim|dark|bright|side")
    ap.add_argument("--lab-objects", default=None, help="lab look: 'around' = chairs, tables, people around the arena")
    ap.add_argument("--relief", type=float, default=0.2,
                    help="surface2: the robot's back stays within +-relief (m) of its take-off height")
    ap.add_argument("--guidance", choices=["v4", "v5"], default="v5",
                    help="v5 (step 8): align at ~14 cm with the Flow deck, drop only when centred < 2 cm for 0.1 s; "
                         "confirm the contact (< 4.5 cm) before cutting the motors, else go around. v4 = old guidance")
    ap.add_argument("--camera", choices=["simple", "realistic"], default="simple",
                    help="simple: 15 fps, fixed 0.1 s latency; realistic: camera_model.py (blur, noise, WiFi)")
    ap.add_argument("--cam-transfer", type=float, default=0.11, help="realistic: WiFi transfer time per frame (s), ~9 fps")
    ap.add_argument("--cam-exposure", type=float, default=0.010, help="realistic: exposure time (s)")
    ap.add_argument("--no-randomise", action="store_true", help="cf: nominal battery/motors/friction")
    ap.add_argument("--cut-delay", type=float, default=0.02, help="cf: touchdown detection -> motors off (s)")
    ap.add_argument("--hold-time", type=float, default=5.0, help="cf: how long it must stay on the walking GO2 (s)")
    ap.add_argument("--json", default=None)
    return ap


def lab_look(args, seed):
    """decorate= argument of build_model for the --lab-* options (None = the plain arena)."""
    if not (args.lab_floor or args.lab_objects):
        return None
    import lab_scene
    return lab_scene.lab_decorator(np.random.default_rng(seed + 990), floor=args.lab_floor, objects=args.lab_objects,
                                   arena=args.arena)


def summarize(results):
    n = len(results)
    ok = [r for r in results if r["result"] == "landed"]
    print(f"\nlanded {len(ok)}/{n}")
    if ok:
        print(f"  mean time to land {np.mean([r['t_land'] for r in ok]):.1f} s, "
              f"mean offset {np.mean([r['offset_cm'] for r in ok]):.1f} cm, "
              f"mean rel. speed {np.mean([r['rel_speed_xy'] for r in ok]):.2f} m/s")
    for kind in ("missed_pad", "slid_off", "hit_ground", "safe_landed", "timeout", "go2_fell", "recording_end"):
        c = sum(r["result"] == kind for r in results)
        if c:
            print(f"  {kind}: {c}")
    z = [r["max_z_err_cm"] for r in results if r["max_z_err_cm"] is not None]
    if z:
        print(f"  max height-estimate error: median {np.median(z):.1f} cm, worst {np.max(z):.1f} cm")


def terrain_boxes(args, seed, rec=None):
    """Terrain rows for build_model: the recording's, the rough terrain, or the pyramid."""
    if rec is not None:
        return rec["boxes"]
    if args.terrain and args.terrain != "pyramid":
        from sim_scene import load_terrain
        return load_terrain(args.terrain, args.terrain_env if args.terrain_env >= 0 else seed)
    return None


def main():
    args = make_parser().parse_args()
    if args.terrain == "pyramid" and args.go2_mode == "nature":
        args.go2_mode = "route"
    rec = load_recording(args.go2_recording)
    detector = Detector(args.detector, args.det_thr) if args.detector else None
    results = []
    for k in range(args.episodes):
        t0 = time.time()
        model = build_model(args.menagerie, arena=args.arena, cam_tilt_deg=args.cam_tilt,
                            boxes=terrain_boxes(args, args.seed + k, rec),
                            decorate=lab_look(args, args.seed + k))
        res, log = run_episode(model, args, args.seed + k, video=args.video if k == 0 else None,
                               detector=detector, rec=rec)
        if k == 0 and args.plot:
            plot_log(log, args.plot)
        res["wall_s"] = round(time.time() - t0, 1)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False))
    summarize(results)
    if args.json:
        json.dump(results, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
