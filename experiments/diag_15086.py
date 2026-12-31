"""Repeats ONE flight of run_s21.sh (base_lab, seed 15086) and prints what was under the drone when its motors stopped.
It only watches: no file of drone_sim_v67 is changed and the flight is the same.
  cd ~/thesis/drone_sim_v67 && python ~/thesis/autonomous-drone-landing-go2/experiments/diag_15086.py"""
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.pop("GUARD", None)
sys.dont_write_bytecode = True
sys.path.insert(0, os.getcwd())
import mujoco
import numpy as np

import dyn_drone
import monte_carlo
import run_sim
import safety

SEED = 15086
now = {"t": 0.0, "next": 20.0}


def describe(m, g):
    """What is geom g: furniture is recognised by the height of its top."""
    if m.geom_bodyid[g] != 0:
        return "GO2 / drone body"
    name = m.geom(g).name
    if name:
        return name
    top = m.geom_pos[g][2] + (m.geom_size[g][2] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else 0.0)
    kind = "TABLE" if abs(top - 0.748) < 0.002 else "CHAIR SEAT" if abs(top - 0.47) < 0.002 else "CHAIR BACK" if abs(top - 0.87) < 0.002 else "other object"
    return "%s, top at %.3f m" % (kind, top)


_ray = run_sim.SceneIO.ray_down
def ray_down(self, origin, direction):
    out = _ray(self, origin, direction)
    now.setdefault("start", np.array(origin, float))          # the odometry counts from the take-off point
    gid = np.zeros(1, np.int32)
    d = mujoco.mj_ray(self.m, self.d, np.asarray(origin, float), np.asarray(direction, float), None, 1, self.cf_body, gid)
    now.update(pos=np.array(origin, float), d=d, what="nothing" if d < 0 else describe(self.m, int(gid[0])),
               solid=d >= 0 and bool(m_solid(self.m, int(gid[0]))))
    return out
def m_solid(m, g):                                    # solid in the drone physics = floor, terrain steps, landing pad
    return m.geom_bodyid[g] == 0 and bool(m.geom(g).name)
run_sim.SceneIO.ray_down = ray_down

_step = safety.Safety.step
def step(self, t, v, yaw_rate, m, pos, *a, **k):
    now["t"], now["est"] = t, np.array(pos, float)
    if t >= now["next"]:
        now["next"] += 10.0
        p = now["pos"]
        print("  t %5.0f s  true x %5.2f y %5.2f z %4.2f | own estimate x %5.2f y %5.2f | %s/%s | below: %s" % (t, *p, *(pos[:2] + now["start"][:2]), m.state, self.mode, now["what"]), flush=True)
    return _step(self, t, v, yaw_rate, m, pos, *a, **k)
safety.Safety.step = step

_stop = dyn_drone.DynDrone.stop_motors
def stop_motors(self):
    if not self.stopped:
        p = now["pos"]
        print("\n== MOTORS OFF at t = %.2f s, x %.2f y %.2f (arena: +-4 m), height of the drone %.2f m" % (now["t"], *p))
        print("   directly below, %.1f cm away: %s%s\n" % (100 * now["d"], now["what"], "" if "GO2" in now["what"] else "  ->  solid in the physics: %s" % ("yes" if now["solid"] else "NO, the drone falls through it")), flush=True)
    return _stop(self)
dyn_drone.DynDrone.stop_motors = stop_motors

if __name__ == "__main__":
    ap = run_sim.make_parser()
    ap.add_argument("--first-seed", type=int, default=15000)
    ap.add_argument("--seed-only", type=int, default=SEED)
    args = ap.parse_args(["--dynamics", "cf", "--camera", "realistic", "--go2-recording", "recs/robust_n10_e*.npz",
                          "--lost-timeout", "1.6", "--pos-lead", "0", "--ghost-guard", "--detector", "detector_v5lab.pt", "--det-thr", "0.7",
                          "--safety", "--lab-floor", "wood", "--lab-objects", "around"] + sys.argv[1:])
    print("== repeating flight", args.seed_only, flush=True)
    t0 = time.time()
    r = monte_carlo._job((args, args.seed_only, "surface2"))
    print("== result:", {k: r.get(k) for k in ("seed", "result", "impact_v", "t_motors_off", "t_land", "safety_reason", "go2_rec")}, "(%.0f s)" % (time.time() - t0))
    print("   expected:  hit_ground, impact_v 3.76, t_motors_off 170.16, t_land 170.56")
