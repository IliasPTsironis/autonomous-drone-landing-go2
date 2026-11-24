"""E1: does the height hold survive stairs and the robot passing below?

The drone is told to hold 1.0 m above the TAKE-OFF floor and flies slowly
across the stairs (3 steps of 12 cm up, landing, 3 down) while the GO2
walks underneath it. The same flight is run with both estimators; we compare
the drone's TRUE height with the wanted 1.0 m.

  python test_flowdeck.py                # prints the table, saves e1_flowdeck.png
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

from drone_model import SimDrone
from estimator import make_estimator
from go2_random import RandomGO2, quat_from_rpy
from sensors import FlowDeck
from sim_scene import SceneIO, build_model

DT = 0.01


def fly(model, kind, seed=0, z_ref=1.0, speed=0.25):
    rng = np.random.default_rng(seed)
    io = SceneIO(model)
    drone = SimDrone(rng, [-2.0, 0.0, 0.03])
    est = make_estimator(kind, [-2.0, 0.0, 0.03])
    flow = FlowDeck(rng)
    # Scripted GO2: walks along y across the drone's path, under the stairs' landing.
    go2 = RandomGO2(rng, v_max=0.0, start=[0.0, -1.7])
    go2.yaw = np.pi / 2
    rows = []
    t = 0.0
    while t < 28.0:
        go2.cmd = np.array([0.3 if 6.0 < t < 20.0 else 0.0, 0.0, 0.0])
        go2.t_next = 1e9
        pos, quat, legs, _ = go2.step(DT)
        io.set_go2(pos, quat, legs)
        io.set_drone(drone.pos, drone.quat())
        io.forward()
        meas = flow.measure(io, drone, go2.v_world, DT)
        p, v = est.step(drone.imu_acc(), meas, drone.R(), DT)
        vx = speed if t > 4.0 and p[0] < 2.0 else 0.0
        v_cmd = np.array([vx, 1.0 * (0.0 - p[1]), np.clip(1.5 * (z_ref - p[2]), -0.4, 0.4)])
        drone.step(v_cmd, v, DT)
        rows.append((t, drone.pos[0], drone.pos[1], drone.pos[2], p[2], meas["on_robot"]))
        t += DT
    return np.array(rows, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", default=os.path.expanduser("~/thesis/mujoco_menagerie"))
    ap.add_argument("--plot", default="e1_flowdeck.png")
    args = ap.parse_args()
    model = build_model(args.menagerie)
    out = {k: fly(model, k) for k in ("surface", "naive")}
    print("E1  hold 1.0 m above the floor, fly over stairs + GO2 (after take-off, t > 5 s)")
    print(f"{'estimator':<10} {'max |z-1.0| (cm)':>18} {'over GO2 (cm)':>15} {'RMS (cm)':>10}")
    for k, r in out.items():
        m = r[:, 0] > 5.0
        err = np.abs(r[m, 3] - 1.0)
        rob = r[m, 5] > 0.5
        over = 100 * err[rob].max() if rob.any() else float("nan")
        print(f"{k:<10} {100 * err.max():18.1f} {over:15.1f} {100 * np.sqrt(np.mean(err ** 2)):10.1f}")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sim_scene import ground_height
        fig, ax = plt.subplots(figsize=(10, 4))
        for k, c in (("naive", "C3"), ("surface", "C0")):
            r = out[k]
            ax.plot(r[:, 1], r[:, 3], c, label=f"{k}: true height")
        xs = np.linspace(-2.2, 2.2, 400)
        ax.fill_between(xs, 0, [ground_height(x, 0.0) for x in xs], color="0.7", label="stairs")
        ax.axhline(1.0, color="k", ls=":", lw=1, label="wanted 1.0 m")
        ax.set_xlabel("drone x (m)"); ax.set_ylabel("z (m)"); ax.legend(fontsize=8)
        ax.set_title("E1: height hold with the Flow deck over stairs, GO2 crossing below at x = 0")
        fig.tight_layout(); fig.savefig(args.plot, dpi=110)
        print("saved", args.plot)


if __name__ == "__main__":
    main()
