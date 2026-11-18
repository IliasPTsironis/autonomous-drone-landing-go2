"""Run landing episodes: random GO2 + searching / tracking / landing Crazyflie.

Examples
  python run_sim.py --video landing.mp4            # one episode with video
  python run_sim.py --episodes 50                  # statistics, no video
  python run_sim.py --episodes 20 --go2-speed 0.5  # faster robot
  python run_sim.py --video drift.mp4 --no-lighthouse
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
from go2_random import RandomGO2
from mission import LandingMission
from sim_scene import CAM_H, CAM_W, PAD_SIZE, SceneIO, build_model
from vision import PadDetector, degrade

DT = 0.01            # simulation step (s)
CAM_FPS = 15         # AI-deck frames per second over WiFi
LATENCY = 0.10       # image capture -> result available on the PC (s)
CF_BOTTOM = 0.02     # drone centre to landing feet (m)
SUCCESS_XY = 0.05    # drone centre must be within +-5 cm of the pad centre


def run_episode(model, args, seed, video=None):
    rng = np.random.default_rng(seed)
    io = SceneIO(model)
    cam_r = mujoco.Renderer(model, CAM_H, CAM_W)
    det = PadDetector()
    go2 = RandomGO2(rng, arena=args.arena, v_max=args.go2_speed, tilt_max_deg=args.go2_tilt)
    # Drone starts on the floor, at least 1.5 m from the robot.
    while True:
        start = rng.uniform(-args.arena / 2 + 0.5, args.arena / 2 - 0.5, 2)
        if np.linalg.norm(start - go2.pos) > 1.5:
            break
    drone = SimDrone(rng, [start[0], start[1], 0.03], lighthouse=not args.no_lighthouse)
    mission = LandingMission(arena=args.arena, search_h=args.search_h)

    vid_r, writer, cam_view = None, None, None
    if video:
        import imageio
        vid_r = mujoco.Renderer(model, 540, 960)
        writer = imageio.get_writer(video, fps=25, quality=7, macro_block_size=8)
        free = mujoco.MjvCamera()
        free.type = mujoco.mjtCamera.mjCAMERA_FREE
        free.distance, free.elevation, free.azimuth = 3.3, -30, 90
        free.lookat[:] = [0, 0, 0.4]

    pending = []           # detections waiting for the WiFi latency
    log = {"t": [], "robot": [], "kf": [], "drone": [], "state": [], "pred_err": [], "meas_err": []}
    res = {"seed": int(seed), "result": "timeout"}
    t, t_cam, t_vid, t_end = 0.0, 0.0, 0.0, None
    last_img, last_corners = None, None
    tilt = 0.0

    while t < args.max_time:
        # 1) world moves
        pos, quat, legs, tilt = go2.step(DT)
        landed = res["result"] == "landed"
        if landed:      # the drone rides on the robot
            pad_p, pad_R = io.pad_pose()
            drone.pos = pad_p + pad_R @ rel_on_pad
            drone.acc[:] = 0
        io.set_go2(pos, quat, legs)
        io.set_drone(drone.pos, drone.quat())
        io.forward()

        # 2) camera frame: render, detect, convert with the drone's OWN pose estimate
        if t >= t_cam and not landed:
            t_cam += 1.0 / CAM_FPS
            cam_r.update_scene(io.d, camera="cf_aideck")
            for f in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION, mujoco.mjtRndFlag.mjRND_SKYBOX):
                cam_r.scene.flags[f] = 0
            gray = degrade(cam_r.render(), rng)
            corners, p_cv = det.detect(gray)
            last_img, last_corners = gray, corners
            if p_cv is not None:
                cam_p, cam_R = io.cam_pose()
                cam_p_est = cam_p - drone.pos + drone.est_pos    # Lighthouse / dead-reckoning
                pad_world = det.to_world(p_cv, cam_p_est, cam_R)
                sigma = 0.005 + 0.012 * p_cv[2]
                pending.append((t + LATENCY, t, pad_world, sigma))
                log["meas_err"].append((round(t, 3), round(float(p_cv[2]), 3),
                                        *(pad_world - io.pad_pose()[0]).round(4).tolist()))

        # 3) decision + control
        arrived = [(tc, p, s) for (ta, tc, p, s) in pending if ta <= t]
        pending = [x for x in pending if x[0] > t]
        if not landed:
            v_cmd = mission.step(t, drone.est_pos, arrived)
            drone.step(v_cmd, DT)

        # prediction quality: KF prediction for "now" vs the real pad position
        pad_p, pad_R = io.pad_pose()
        if mission.kf.ready and not landed and mission.state in ("TRACK", "BLIND"):
            pr, _ = mission.kf.predict(t)
            log["pred_err"].append(float(np.linalg.norm(pr[:2] - pad_p[:2])))

        # 4) touchdown?
        if not landed and res["result"] == "timeout" and t > 1.0:
            rel = pad_R.T @ (drone.pos - pad_p)
            if rel[2] - CF_BOTTOM <= 0.0 and abs(rel[0]) < PAD_SIZE / 2 + 0.05 and abs(rel[1]) < PAD_SIZE / 2 + 0.05:
                v_rel = drone.vel - np.r_[go2.v_world, 0.0]
                ok = max(abs(rel[0]), abs(rel[1])) < SUCCESS_XY and np.linalg.norm(v_rel[:2]) < 0.35
                res.update(result="landed" if ok else "missed_pad", t_land=round(t, 2),
                           offset_cm=round(100 * float(np.hypot(rel[0], rel[1])), 1),
                           rel_speed_xy=round(float(np.linalg.norm(v_rel[:2])), 3),
                           vz=round(float(drone.vel[2]), 3), robot_tilt_deg=round(float(tilt), 1),
                           robot_speed=round(float(np.linalg.norm(go2.v_world)), 2))
                rel_on_pad = np.array([rel[0], rel[1], CF_BOTTOM])
                t_end = t + 2.0
                if not ok:
                    break
            elif drone.pos[2] < 0.02 and mission.state != "TAKEOFF":
                res.update(result="hit_floor", t_land=round(t, 2))
                break

        # logging
        if int(round(t / DT)) % 5 == 0:
            log["t"].append(round(t, 2))
            log["robot"].append(pad_p[:2].round(4).tolist())
            log["kf"].append(mission.kf.x[:2].round(4).tolist() if mission.kf.ready else None)
            log["drone"].append(drone.pos.round(4).tolist())
            log["state"].append(mission.state if not landed else "LANDED")

        # 5) video frame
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
                cv2.rectangle(frame, (960 - CAM_W - 11, 9), (950, 10 + CAM_H), (255, 255, 255), 1)
            st = "LANDED" if landed else mission.state
            txt = [f"t = {t:5.1f} s   state: {st}",
                   f"GO2 speed {np.linalg.norm(go2.v_world):.2f} m/s   back tilt {tilt:4.1f} deg",
                   f"drone height {drone.pos[2]:.2f} m"]
            if mission.kf.ready and not landed:
                txt.append(f"Kalman: robot v = ({mission.kf.x[2]:+.2f}, {mission.kf.x[3]:+.2f}) m/s")
            box = frame[0:20 + 26 * len(txt), 0:520]
            box[:] = (0.4 * box).astype(np.uint8)          # dark background for the text
            for i, s in enumerate(txt):
                cv2.putText(frame, s, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            writer.append_data(frame)

        t += DT
        if t_end is not None and t >= t_end:
            break

    if writer is not None:
        writer.close()
    res["t_first_seen"] = None if mission.t_first_seen is None else round(mission.t_first_seen, 2)
    res["n_lost"] = mission.n_lost
    if log["pred_err"]:
        res["pred_err_cm_mean"] = round(100 * float(np.mean(log["pred_err"])), 1)
    return res, log


def plot_log(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = np.array(log["robot"]); d = np.array(log["drone"]); t = np.array(log["t"])
    kf = np.array([k if k is not None else [np.nan, np.nan] for k in log["kf"]])
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(r[:, 0], r[:, 1], "k-", lw=2, label="GO2 (real)")
    ax[0].plot(kf[:, 0], kf[:, 1], "C1--", label="GO2 (Kalman estimate)")
    ax[0].plot(d[:, 0], d[:, 1], "C0-", lw=1, label="drone")
    ax[0].plot(d[0, 0], d[0, 1], "C0o"); ax[0].plot(r[0, 0], r[0, 1], "ko")
    ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_title("Top view (m)")
    ax[1].plot(t, d[:, 2], "C0", label="drone height")
    states = log["state"]
    colors = {"TAKEOFF": "0.9", "SEARCH": "C2", "TRACK": "C1", "BLIND": "C3", "REACQUIRE": "C4", "LANDED": "C7"}
    for i in range(len(t) - 1):
        ax[1].axvspan(t[i], t[i + 1], color=colors[states[i]], alpha=0.15, lw=0)
    for s, c in colors.items():
        ax[1].plot([], [], color=c, alpha=0.4, lw=8, label=s)
    ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("m"); ax[1].legend(fontsize=8); ax[1].set_title("Height and phase")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", default=os.path.expanduser("~/thesis/mujoco_menagerie"))
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None, help="mp4 file (only the first episode is recorded)")
    ap.add_argument("--plot", default=None, help="png with top view + height (first episode)")
    ap.add_argument("--arena", type=float, default=5.0)
    ap.add_argument("--go2-speed", type=float, default=0.3, help="max GO2 speed (m/s)")
    ap.add_argument("--go2-tilt", type=float, default=5.0, help="max slow back tilt from terrain (deg)")
    ap.add_argument("--search-h", type=float, default=1.1, help="search height above the floor (m)")
    ap.add_argument("--max-time", type=float, default=90.0)
    ap.add_argument("--no-lighthouse", action="store_true")
    ap.add_argument("--json", default=None, help="save all episode results here")
    args = ap.parse_args()

    model = build_model(args.menagerie, arena=args.arena)
    results = []
    for k in range(args.episodes):
        t0 = time.time()
        res, log = run_episode(model, args, args.seed + k, video=args.video if k == 0 else None)
        if k == 0 and args.plot:
            plot_log(log, args.plot)
        res["wall_s"] = round(time.time() - t0, 1)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False))
    n = len(results)
    ok = [r for r in results if r["result"] == "landed"]
    print(f"\nlanded {len(ok)}/{n}")
    if ok:
        print(f"  mean time to land {np.mean([r['t_land'] for r in ok]):.1f} s, "
              f"mean offset {np.mean([r['offset_cm'] for r in ok]):.1f} cm, "
              f"mean rel. speed {np.mean([r['rel_speed_xy'] for r in ok]):.2f} m/s")
    for kind in ("missed_pad", "hit_floor", "timeout"):
        c = sum(r["result"] == kind for r in results)
        if c:
            print(f"  {kind}: {c}")
    if args.json:
        json.dump(results, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
