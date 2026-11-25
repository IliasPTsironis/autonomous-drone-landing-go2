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
from sim_scene import CAM_H, CAM_OFFSET, CAM_W, PAD_SIZE, SceneIO, build_model, ground_height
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
        ray = np.array([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], 1.0])
        return ray / np.linalg.norm(ray) * d[3], d[0]          # OpenCV camera frame, score


def run_episode(model, args, seed, video=None, detector=None, rec=None):
    rng = np.random.default_rng(seed)
    io = SceneIO(model)
    cam_r = mujoco.Renderer(model, CAM_H, CAM_W)
    det = PadDetector()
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
    drone = SimDrone(rng, [pad0[0], pad0[1], pad0[2] + CF_BOTTOM])
    est = make_estimator(args.estimator, [0.0, 0.0, CF_BOTTOM])
    flow = FlowDeck(rng)
    lim = args.arena / 2 - 0.7
    free_time = float(rng.uniform(*args.free_time))
    # Heights in the odometry frame are measured from the take-off pad.
    mission = LandingMission(free_time=free_time, bounds=[-lim - start, lim - start], rng=rng,
                             cruise_h=args.cruise_h, scan_h=args.scan_h - pad0[2])

    vid_r, writer, free = None, None, None
    if video:
        import imageio
        vid_r = mujoco.Renderer(model, 540, 960)
        writer = imageio.get_writer(video, fps=25, quality=7, macro_block_size=8)
        free = mujoco.MjvCamera()
        free.type = mujoco.mjtCamera.mjCAMERA_FREE
        free.distance, free.elevation, free.azimuth = 5.0, -35, 90
        free.lookat[:] = [0, 0, 0.4]

    pending = []
    pending_c = []          # detector hits waiting for the latency
    log = {k: [] for k in ("t", "robot", "kf", "drone", "est", "state", "pred_err", "z_err")}
    res = {"seed": int(seed), "estimator": args.estimator, "result": "timeout"}
    t, t_cam, t_vid, t_end = 0.0, 0.0, 0.0, None
    last_img, last_corners, tilt, rel_on_pad = None, None, 0.0, None
    pad_p, pad_R = io.pad_pose()
    v_est = np.zeros(3)
    est_pos = est.p.copy()

    while t < args.max_time:
        # 1) world
        pos, quat, legs, tilt = go2.step(DT)
        landed = res["result"] == "landed"
        if landed:
            pad_p, pad_R = io.pad_pose()
            drone.pos = pad_p + pad_R @ rel_on_pad
            drone.acc[:] = 0
        io.set_go2(pos, quat, legs)
        io.set_drone(drone.pos, drone.quat())
        io.forward()

        # 2) Flow deck + IMU -> drone's own estimate (odometry frame)
        if not landed:
            meas = flow.measure(io, drone, go2.v_world, DT)
            est_pos, v_est = est.step(drone.imu_acc(), meas, drone.R(), DT)

        # 3) AI deck frame
        if t >= t_cam and not landed:
            t_cam += 1.0 / CAM_FPS
            cam_r.update_scene(io.d, camera="cf_aideck")
            for f in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION, mujoco.mjtRndFlag.mjRND_SKYBOX):
                cam_r.scene.flags[f] = 0
            gray = degrade(cam_r.render(), rng)
            corners, p_cv, R_cv, which = det.detect(gray)
            last_img, last_corners = gray, corners
            if p_cv is not None:
                _, cam_R = io.cam_pose()                       # attitude from the IMU
                cam_p_est = est_pos + drone.R() @ CAM_OFFSET   # position from odometry
                p_odom, yaw = det.to_frame(p_cv, R_cv, cam_p_est, cam_R)
                sigma = (0.004 + 0.008 * p_cv[2]) if which == "big" else (0.003 + 0.02 * p_cv[2])
                pending.append((t + LATENCY, t, (*p_odom, yaw), sigma))
            elif detector is not None and mission.state in ("SCAN", "APPROACH", "REACQUIRE"):
                hit = detector(gray)
                if hit is not None:
                    _, cam_R = io.cam_pose()
                    cam_p_est = est_pos + drone.R() @ CAM_OFFSET
                    p_odom = cam_p_est + cam_R @ (np.diag([1.0, -1.0, -1.0]) @ hit[0])
                    pending_c.append((t + LATENCY, t, p_odom[:2]))
                    res["detector_hits"] = res.get("detector_hits", 0) + 1
                    true_xy = io.pad_pose()[0][:2] - drone.pos[:2] + est_pos[:2]
                    res.setdefault("det_err_m", []).append(round(float(np.linalg.norm(p_odom[:2] - true_xy)), 2))

        # 4) decision + control
        arrived = [(tc, p, s) for (ta, tc, p, s) in pending if ta <= t]
        pending = [x for x in pending if x[0] > t]
        if not landed:
            prev_state = mission.state
            arrived_c = [(tc, p) for (ta, tc, p) in pending_c if ta <= t]
            pending_c = [x for x in pending_c if x[0] > t]
            v_cmd, yaw_rate = mission.step(t, est_pos, drone.yaw, arrived, DT, arrived_c)
            if mission.state == "SCAN" and prev_state == "FREE":
                res["robot_dist_at_scan"] = round(float(np.linalg.norm(pad_p[:2] - drone.pos[:2])), 2)
            # Tell the estimator whether the Flow deck is looking at the robot.
            if mission.kf.ready and t - mission.t_last_meas < 1.0:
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
                drone.step(v_ctrl, v_meas, DT, yaw_rate)
            else:
                drone.step(v_cmd, v_est, DT, yaw_rate)

        pad_p, pad_R = io.pad_pose()
        if not landed:
            log["z_err"].append(abs(est_pos[2] - (drone.pos[2] - pad0[2])))   # odometry z is relative to the take-off pad
        if mission.kf.ready and not landed and mission.state in ("TRACK", "BLIND"):
            # prediction error in the RELATIVE frame (odometry drift removed)
            pr, _ = mission.kf.predict(t)
            rel_est = pr[:2] - est_pos[:2]
            rel_true = pad_p[:2] - drone.pos[:2]
            log["pred_err"].append(float(np.linalg.norm(rel_est - rel_true)))

        # 5) touchdown?
        if not landed and res["result"] == "timeout" and mission.state in ("TRACK", "BLIND"):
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
            t_vid += 1 / 25
            mid = 0.5 * (pad_p + drone.pos)
            free.lookat[:] = free.lookat + 0.08 * (mid - free.lookat)
            free.azimuth += 0.15
            vid_r.update_scene(io.d, camera=free)
            frame = vid_r.render().copy()
            if last_img is not None:
                inset = cv2.cvtColor(last_img, cv2.COLOR_GRAY2RGB)
                if last_corners is not None:
                    cv2.polylines(inset, [last_corners.reshape(4, 2).astype(np.int32)], True, (0, 255, 0), 2)
                frame[10:10 + CAM_H, 960 - CAM_W - 10:950] = inset
            st = "LANDED" if landed else mission.state
            txt = [f"t = {t:5.1f} s   state: {st}   estimator: {args.estimator}",
                   f"GO2 speed {np.linalg.norm(go2.v_world):.2f} m/s   back tilt {tilt:4.1f} deg",
                   f"drone z true {drone.pos[2]:.2f} m   estimated {est_pos[2]:.2f} m"]
            box = frame[0:20 + 26 * len(txt), 0:560]
            box[:] = (0.4 * box).astype(np.uint8)
            for i, s in enumerate(txt):
                cv2.putText(frame, s, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            writer.append_data(frame)

        t += DT
        if t_end is not None and t >= t_end:
            break

    if writer is not None:
        writer.close()
    res["t_first_seen"] = None if mission.t_first_seen is None else round(mission.t_first_seen, 2)
    if mission.t_search_start is not None:
        res["t_search_start"] = round(mission.t_search_start, 2)
        if mission.t_first_seen is not None:
            res["search_s"] = round(mission.t_first_seen - mission.t_search_start, 2)
            if "t_land" in res:
                res["detect_to_land_s"] = round(res["t_land"] - mission.t_first_seen, 2)
    res["n_lost"] = mission.n_lost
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
    ap.add_argument("--plot", default=None)
    ap.add_argument("--arena", type=float, default=8.0)
    ap.add_argument("--estimator", choices=["surface", "naive"], default="surface")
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
    ap.add_argument("--detector", default=None, help="detector.pt from train_detector.py (long-range GO2 detection)")
    ap.add_argument("--max-time", type=float, default=180.0)
    ap.add_argument("--json", default=None)
    return ap


def summarize(results):
    n = len(results)
    ok = [r for r in results if r["result"] == "landed"]
    print(f"\nlanded {len(ok)}/{n}")
    if ok:
        print(f"  mean time to land {np.mean([r['t_land'] for r in ok]):.1f} s, "
              f"mean offset {np.mean([r['offset_cm'] for r in ok]):.1f} cm, "
              f"mean rel. speed {np.mean([r['rel_speed_xy'] for r in ok]):.2f} m/s")
    for kind in ("missed_pad", "hit_ground", "timeout"):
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
    detector = Detector(args.detector) if args.detector else None
    results = []
    for k in range(args.episodes):
        t0 = time.time()
        model = build_model(args.menagerie, arena=args.arena, cam_tilt_deg=args.cam_tilt,
                            boxes=terrain_boxes(args, args.seed + k, rec))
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
