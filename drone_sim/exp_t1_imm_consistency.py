"""T1 (step 7): is the IMM's uncertainty honest? NEES test on the real GO2 motion.

The fastf recordings (trained policy, full-collision physics) give the true pad path.
We feed the IMM camera-like measurements (every ~0.11 s with jitter, 1 cm noise, yaw noise)
and, at every measurement, compare the prediction h seconds ahead with the truth:
    e = true - predicted,  P = IMM predicted covariance,  NEES = e' P^-1 e
For a consistent 2-D filter the mean NEES is 2. Much smaller = the filter is too
pessimistic (covariance too large) - the probabilistic descent gate then never opens.

python exp_t1_imm_consistency.py recs/fastf_n10_e*.npz
"""
import argparse
import glob
import json
import numpy as np

from tracker import IMMTracker
from sim_scene import PAD_TOP_Z


def quat_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pad_path(rec):
    q = rec["qpos"]
    P, Y = [], []
    for row in q:
        R = quat_R(row[3:7])
        P.append(row[:3] + R @ np.array([0, 0, PAD_TOP_Z]))
        Y.append(np.arctan2(R[1, 0], R[0, 0]))
    return np.array(P), np.array(Y)


def run(rec, rng, horizons, q_scale=1.0, sigma=0.01, period=0.11):
    P, Y = pad_path(rec)
    dt = float(rec["dt"])
    n = len(P)
    T = n * dt
    kf = IMMTracker(q_scale=q_scale)
    out = {h: {"nees": [], "err": [], "sig": []} for h in horizons}
    t = 2.5
    while t < T - max(horizons) - 0.1:
        k = int(t / dt)
        z = (P[k, 0] + rng.normal(0, sigma), P[k, 1] + rng.normal(0, sigma), P[k, 2], Y[k] + rng.normal(0, 0.03))
        kf.update(t, z, sigma)
        if kf.n_updates > 10:
            for h in horizons:
                p, _ = kf.predict(t + h)
                C = kf.predict_pos_cov(t + h)
                e = P[int((t + h) / dt), :2] - p[:2]
                out[h]["nees"].append(float(e @ np.linalg.solve(C, e)))
                out[h]["err"].append(float(np.linalg.norm(e)))
                out[h]["sig"].append(float(np.sqrt(np.trace(C))))
        t += period * float(np.exp(rng.normal(0, 0.3)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--q-scales", default="1,0.3,0.1,0.03")
    ap.add_argument("--out", default="t1_imm_consistency.json")
    a = ap.parse_args()
    files = sorted(sum([glob.glob(f) for f in a.files], []))
    horizons = [0.2, 0.4, 0.6]
    res = {}
    for qs in [float(x) for x in a.q_scales.split(",")]:
        agg = {h: {"nees": [], "err": [], "sig": []} for h in horizons}
        for i, f in enumerate(files):
            r = run(dict(np.load(f)), np.random.default_rng(i), horizons, q_scale=qs)
            for h in horizons:
                for k in agg[h]:
                    agg[h][k] += r[h][k]
        res[qs] = {}
        for h in horizons:
            ne = np.array(agg[h]["nees"])
            err = np.array(agg[h]["err"])
            sig = np.array(agg[h]["sig"])
            res[qs][h] = dict(mean_nees=float(ne.mean()), p95_err_cm=float(100 * np.percentile(err, 95)),
                              rms_err_cm=float(100 * np.sqrt((err ** 2).mean())),
                              mean_sigma_cm=float(100 * sig.mean()),
                              frac_inside_2sigma=float(np.mean(ne < 6.18)))     # chi2(2) 95.4 %
            print(f"q x{qs:<5} h={h:.1f}s  NEES {ne.mean():6.2f} (ideal 2)  err rms {res[qs][h]['rms_err_cm']:5.1f} cm"
                  f"  p95 {res[qs][h]['p95_err_cm']:5.1f}  predicted sigma {res[qs][h]['mean_sigma_cm']:5.1f} cm"
                  f"  inside 2-sigma {100 * res[qs][h]['frac_inside_2sigma']:4.0f} % (ideal 95)")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
