"""Detector images in a "lab": floors, lighting, chairs / tables / people (lab_scene.py).

Test set   (paired: the SAME robot and camera poses in every condition):
  python gen_dataset_lab.py --test --groups 50 --recs "recs/robust_n10_e*.npz" --out data/lab_test.npz
Training set (random mix of conditions, only FLOORS_TRAIN, terrains 0-49):
  python gen_dataset_lab.py --groups 500 --seed 1 --out data/lab_train_1.npz
"""
import argparse
import glob
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np

import lab_scene
import sim_scene
from camera_model import CameraParams, ImageDegrader
from gen_dataset import BOX, NET_H, NET_W, project
from go2_random import RandomGO2, quat_from_rpy
from sim_scene import CAM_FOVY, CAM_H, CAM_W, SceneIO, build_model, camera_matrix, ground_height

#        name             floor       light     objects
TESTS = [("normal", None, "normal", None),
         ("dim", None, "dim", None), ("dark", None, "dark", None), ("bright", None, "bright", None),
         ("side", None, "side", None),
         ("wood", "wood", "normal", None), ("terrazzo", "terrazzo", "normal", None), ("hex", "hex", "normal", None),
         ("around", None, "normal", "around"), ("near", None, "normal", "near"),
         ("all", "wood", "dim", "around"),
         ("no_marker", None, "normal", None)]          # the bare robot: does the CNN see the GO2 or the ArUco?
PER_GROUP = 8


def group_poses(rng, rec, terrain, env, arena=8.0):
    """One robot pose on one terrain + PER_GROUP camera poses."""
    if rec is not None:
        boxes = rec["boxes"]; q = rec["qpos"][rng.integers(400, len(rec["qpos"]))]
        pos, quat, legs = q[:3].copy(), q[3:7].copy(), q[7:19].copy()
        sim_scene.STAIRS[:] = [tuple(map(float, b)) for b in boxes]
    else:
        boxes = sim_scene.load_terrain(terrain, env)
        sim_scene.STAIRS[:] = [tuple(map(float, b)) for b in boxes]
        h = arena / 2 - 0.4
        g = RandomGO2(rng, arena=arena, start=rng.uniform(-h, h, 2))
        g.phase = rng.uniform(0, 2 * np.pi)
        g.ground = np.mean([ground_height(*(g.pos + d)) for d in ((0.19, 0.09), (0.19, -0.09), (-0.19, 0.09), (-0.19, -0.09))])
        g.terrain = rng.uniform(-1, 1, 2) * np.deg2rad(4)
        pos, quat, legs, _ = g.pose(moving=float(rng.random() < 0.7))
    cams = []
    for _ in range(PER_GROUP):
        d, a = rng.uniform(0.3, 6.0), rng.uniform(-np.pi, np.pi)
        dp = np.r_[np.clip(pos[:2] + d * np.array([np.cos(a), np.sin(a)]), -arena / 2, arena / 2), 0.0]
        dp[2] = ground_height(*dp[:2]) + rng.uniform(0.4, 2.6)
        yaw = np.arctan2(pos[1] - dp[1], pos[0] - dp[0]) + \
            (rng.normal(0, 0.5) if rng.random() < 0.75 else rng.uniform(-np.pi, np.pi))
        tilt = rng.normal(0, np.deg2rad(4), 2)
        cams.append((dp, quat_from_rpy(tilt[0], tilt[1], yaw), rng.normal(0, 0.4, 3)))
    return boxes, (pos, quat, legs), cams


def render_group(menagerie, boxes, go2, cams, floor, light, objects, rng, marker=True):
    pos, quat, legs = go2
    deco = lab_scene.lab_decorator(rng, floor, light, objects, centre=pos[:2], keep=[c[0][:2] for c in cams])
    m = build_model(menagerie, cam_tilt_deg=25.0, boxes=boxes, decorate=deco)
    lab_scene.set_light(m, light, rng)
    if not marker:
        m.geom("pad").rgba[3] = 0.0
    io = SceneIO(m)
    ren = mujoco.Renderer(m, CAM_H, CAM_W)
    K = camera_matrix()
    imgs, labs, full = [], [], []
    io.set_go2(pos, quat, legs)
    for dp, dq, omega in cams:
        io.set_drone(dp, dq)
        io.forward()
        cam_p, cam_R = io.cam_pose()
        ren.update_scene(io.d, camera="cf_aideck")
        ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(light == "side")
        ren.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        ren.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        g = ImageDegrader(CameraParams(fovy_deg=CAM_FOVY), rng)(ren.render(), omega)
        g = lab_scene.camera_light_noise(g, light, rng)
        full.append(g)
        imgs.append(cv2.resize(g, (NET_W, NET_H), interpolation=cv2.INTER_AREA))
        lab = np.zeros(6, np.float32)
        pts = pos + BOX @ io.d.xmat[m.body("base").id].reshape(3, 3).T
        uv, ok = project(pts, cam_p, cam_R, K)
        cuv, cok = project(pos[None], cam_p, cam_R, K)
        if ok.all() and cok[0]:
            (x0, y0), (x1, y1) = uv.min(0), uv.max(0)
            a0, b0, a1, b1 = max(x0, 0), max(y0, 0), min(x1, CAM_W), min(y1, CAM_H)
            inside = (a1 - a0) * (b1 - b0) / max((x1 - x0) * (y1 - y0), 1e-6) if a1 > a0 and b1 > b0 else 0
            c = cuv[0]
            v = pos - cam_p
            _, on_robot = io.ray_down(cam_p, v / np.linalg.norm(v))
            if 0 <= c[0] < CAM_W and 0 <= c[1] < CAM_H and inside > 0.4 and on_robot:
                lab[:] = [1, c[0] / CAM_W, c[1] / CAM_H, (a1 - a0) / CAM_W, (b1 - b0) / CAM_H, np.linalg.norm(v)]
        labs.append(lab)
    ren.close()
    return imgs, labs, full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", default=os.path.expanduser("~/thesis/mujoco_menagerie"))
    ap.add_argument("--terrain", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "nature10.npy"))
    ap.add_argument("--recs", default=None, help="GO2 recordings (glob): real robot poses")
    ap.add_argument("--groups", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    recs = [np.load(f) for f in sorted(glob.glob(args.recs))] if args.recs else []
    recs = [{"boxes": r["boxes"], "qpos": r["qpos"]} for r in recs]
    X, L, C = [], [], []
    for g in range(args.groups):
        rng = np.random.default_rng([args.seed, g])
        rec = recs[g % len(recs)] if recs else None
        boxes, go2, cams = group_poses(rng, rec, args.terrain, int(rng.integers(0, 50)))
        if args.test:
            conds = TESTS
        else:
            conds = [("train", rng.choice([None, *lab_scene.FLOORS_TRAIN], p=[0.28] + [0.09] * 8),
                      str(rng.choice(lab_scene.LIGHTS, p=[0.4, 0.2, 0.15, 0.125, 0.125])),
                      rng.choice([None, "around", "near"], p=[0.25, 0.4, 0.35]))]
        for k, (name, fl, li, ob) in enumerate(conds):
            im, la, _ = render_group(args.menagerie, boxes, go2, cams, fl, li, ob, np.random.default_rng([args.seed, g, 7]),
                                         marker=(name != "no_marker") if args.test else bool(rng.random() < 0.7))
            X += im; L += la; C += [name] * len(im)
        if (g + 1) % 25 == 0:
            print(f"{g + 1}/{args.groups}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, images=np.array(X), labels=np.array(L), cond=np.array(C))
    print(f"saved {args.out}: {len(X)} images")


if __name__ == "__main__":
    main()
