"""Training images for the GO2 detector, rendered from the AI-deck camera.

Each sample: random GO2 pose (anywhere in the arena, also on the pyramid,
random gait phase and yaw), random drone position 0.3-6 m away at 0.4-2.6 m
height (scan height 2.3 m), yaw roughly towards the robot (sometimes away -> negatives), random
floor colour and light. The label comes from the simulator: the robot's
bounding box projected into the image, its distance, and whether it is
visible at all (in the image and not hidden behind the pyramid).

  python gen_dataset.py --n 20000 --out data/train.npz
  python gen_dataset.py --n 2000 --seed 1 --out data/val.npz
Images are stored at the network input size (160 x 120, grayscale uint8).
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np

import sim_scene
from go2_random import RandomGO2, quat_from_rpy
from sim_scene import CAM_H, CAM_W, SceneIO, build_model, camera_matrix, ground_height
from vision import degrade

NET_W, NET_H = 160, 120
# Box around the robot in its base frame (body + legs), metres.
BOX = np.array([[x, y, z] for x in (-0.38, 0.38) for y in (-0.17, 0.17) for z in (-0.30, 0.10)])


def project(points_w, cam_p, cam_R, K):
    pc = (points_w - cam_p) @ cam_R               # world -> MuJoCo camera frame
    z = -pc[:, 2]                                  # depth along the viewing direction
    ok = z > 0.05
    u = K[0, 2] + K[0, 0] * pc[:, 0] / np.maximum(z, 1e-6)
    v = K[1, 2] - K[1, 1] * pc[:, 1] / np.maximum(z, 1e-6)
    return np.stack([u, v], 1), ok


def randomize_look(m, rng, base):
    """Floor colour / texture brightness and light intensity."""
    for i in range(m.nmat):
        if base["mat"][i] is not None:
            m.mat_rgba[i, :3] = np.clip(base["mat"][i] * rng.uniform(0.5, 1.4, 3), 0, 1)
    m.light_diffuse[:] = base["light"] * rng.uniform(0.4, 1.3)
    m.light_ambient[:] = np.clip(base["amb"] + rng.uniform(0, 0.3), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", default=os.path.expanduser("~/thesis/mujoco_menagerie"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cam-tilt", type=float, default=25.0)
    ap.add_argument("--d-max", type=float, default=6.0, help="max horizontal drone-robot distance (m)")
    ap.add_argument("--h-min", type=float, default=0.4, help="drone height above the ground, min (m)")
    ap.add_argument("--h-max", type=float, default=2.6, help="drone height above the ground, max (m)")
    ap.add_argument("--arena", type=float, default=8.0)
    ap.add_argument("--out", default="data/train.npz")
    ap.add_argument("--go2-recording", default=None,
                    help="record_go2.py .npz: robot poses (and terrain) from the trained policy")
    ap.add_argument("--preview", default=None, help="save a jpg grid of the first samples")
    ap.add_argument("--terrain", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "nature10.npy"),
                    help="rough terrain .npy; 'pyramid' for the single pyramid")
    ap.add_argument("--terrain-envs", default="0-49", help="terrains of the .npy to use, e.g. 0-49 (equal shares)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rec = np.load(args.go2_recording) if args.go2_recording else None
    a, b = (int(x) for x in args.terrain_envs.split("-"))
    envs = list(range(a, b + 1)) if args.terrain != "pyramid" and rec is None else [None]
    K = camera_matrix()
    cur_env, m = -1, None

    def setup(env):
        boxes = rec["boxes"] if rec is not None else \
            (sim_scene.load_terrain(args.terrain, env) if env is not None else None)
        m = build_model(args.menagerie, arena=args.arena, cam_tilt_deg=args.cam_tilt, boxes=boxes)
        io = SceneIO(m)
        ren = mujoco.Renderer(m, CAM_H, CAM_W)
        floor_mats = {i for i in range(m.nmat) if "ground" in (m.mat(i).name or "") or "floor" in (m.mat(i).name or "")}
        base = {"mat": [m.mat_rgba[i, :3].copy() if i in floor_mats else None for i in range(m.nmat)],
                "light": m.light_diffuse.copy(), "amb": m.light_ambient.copy()}
        return m, io, ren, base

    imgs = np.zeros((args.n, NET_H, NET_W), np.uint8)
    lab = np.zeros((args.n, 6), np.float32)        # visible, cx, cy, w, h (0..1), distance (m)
    half = args.arena / 2 - 0.4
    for k in range(args.n):
        env = envs[k * len(envs) // args.n]
        if env != cur_env or m is None:
            m, io, ren, base = setup(env)
            cur_env = env
        randomize_look(m, rng, base)
        # Robot: random place, also on the pyramid, random gait phase.
        g = RandomGO2(rng, arena=args.arena, start=rng.uniform(-half, half, 2))
        g.phase = rng.uniform(0, 2 * np.pi)
        g.ground = np.mean([ground_height(*(g.pos + d)) for d in ((0.19, 0.09), (0.19, -0.09), (-0.19, 0.09), (-0.19, -0.09))])
        g.terrain = rng.uniform(-1, 1, 2) * np.deg2rad(4)
        pos, quat, legs, _ = g.pose(moving=float(rng.random() < 0.7))
        if rec is not None:                 # a real pose of the trained policy instead
            q = rec["qpos"][rng.integers(len(rec["qpos"]))]
            pos, quat, legs = q[:3].copy(), q[3:7].copy(), q[7:19].copy()
        io.set_go2(pos, quat, legs)
        # Drone: distance, height, yaw (mostly towards the robot).
        d = rng.uniform(0.3, args.d_max)
        a = rng.uniform(-np.pi, np.pi)
        dp = np.r_[pos[:2] + d * np.array([np.cos(a), np.sin(a)]), 0.0]
        dp[:2] = np.clip(dp[:2], -args.arena / 2, args.arena / 2)
        dp[2] = ground_height(*dp[:2]) + rng.uniform(args.h_min, args.h_max)
        bearing = np.arctan2(pos[1] - dp[1], pos[0] - dp[0])
        yaw = bearing + (rng.normal(0, 0.5) if rng.random() < 0.75 else rng.uniform(-np.pi, np.pi))
        tilt = rng.normal(0, np.deg2rad(4), 2)          # the drone's own roll / pitch while flying
        io.set_drone(dp, quat_from_rpy(tilt[0], tilt[1], yaw))
        io.forward()
        cam_p, cam_R = io.cam_pose()
        ren.update_scene(io.d, camera="cf_aideck")
        img = degrade(ren.render(), rng, noise=rng.uniform(2, 8))
        imgs[k] = cv2.resize(img, (NET_W, NET_H), interpolation=cv2.INTER_AREA)

        # Label: projected box, clipped to the image.
        Rb = io.d.xmat[m.body("base").id].reshape(3, 3)
        pts = pos + BOX @ Rb.T
        uv, ok = project(pts, cam_p, cam_R, K)
        centre_uv, cok = project(pos[None], cam_p, cam_R, K)
        vis = False
        if ok.all() and cok[0]:
            x0, y0 = uv.min(0); x1, y1 = uv.max(0)
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, CAM_W), min(y1, CAM_H)
            inside = (cx1 - cx0) * (cy1 - cy0) / max((x1 - x0) * (y1 - y0), 1e-6) if cx1 > cx0 and cy1 > cy0 else 0
            c = centre_uv[0]
            in_img = 0 <= c[0] < CAM_W and 0 <= c[1] < CAM_H
            # Hidden behind the pyramid? Cast a ray from the camera to the body.
            dirv = pos - cam_p
            dist, on_robot = io.ray_down(cam_p, dirv / np.linalg.norm(dirv))
            vis = in_img and inside > 0.4 and on_robot
            if vis:
                lab[k] = [1, c[0] / CAM_W, c[1] / CAM_H, (cx1 - cx0) / CAM_W, (cy1 - cy0) / CAM_H,
                          np.linalg.norm(pos - cam_p)]
        if (k + 1) % 500 == 0:
            print(f"{k + 1}/{args.n}  visible so far {lab[:k + 1, 0].mean():.0%}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, images=imgs, labels=lab, cam_tilt=args.cam_tilt)
    print(f"saved {args.out}: {args.n} images, {int(lab[:, 0].sum())} with the robot visible")
    if args.preview:
        tiles = []
        for k in range(min(24, args.n)):
            t = cv2.cvtColor(imgs[k], cv2.COLOR_GRAY2BGR)
            if lab[k, 0]:
                cx, cy, w, h = lab[k, 1] * NET_W, lab[k, 2] * NET_H, lab[k, 3] * NET_W, lab[k, 4] * NET_H
                cv2.rectangle(t, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), (0, 255, 0), 1)
                cv2.putText(t, f"{lab[k, 5]:.1f}m", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
            tiles.append(t)
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
        cv2.imwrite(args.preview, np.vstack(rows))


if __name__ == "__main__":
    main()
