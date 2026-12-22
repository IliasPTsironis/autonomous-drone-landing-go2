"""Robustness of the GO2 detector: recall and false detections per condition (paired images, lab_test.npz).
  python test_cnn_lab.py --data data/lab_test.npz --models detector_v3.pt,detector_v4.pt --out cnn_lab.json"""
import argparse
import json

import numpy as np
import torch

from train_detector import GO2Net, decode


def load(path):
    ck = torch.load(path, map_location="cpu"); net = GO2Net(ck.get("width", 1.0)); net.load_state_dict(ck["state"]); net.eval()
    return net


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


@torch.no_grad()
def run(net, x, thr):
    out = []
    for i in range(0, len(x), 256):
        out += decode(net(torch.from_numpy(x[i:i + 256, None].astype(np.float32) / 255.0)), thr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/lab_test.npz"); ap.add_argument("--models", default="detector_v3.pt")
    ap.add_argument("--thr", type=float, default=0.6, help="same threshold as run_sim.py")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = np.load(a.data); X, L, C = d["images"], d["labels"], d["cond"]
    res = {}
    for mp in a.models.split(","):
        dets = run(load(mp), X, a.thr)
        print(f"\n{mp}\ncondition    recall [95 %]          <2m   2-4m   >4m | wrong place, robot visible | false, robot not visible")
        for c in dict.fromkeys(C):
            I = np.where(C == c)[0]; hit = {"n": [], "d": []}; wrong = fa = nneg = 0
            for i in I:
                l, q = L[i], dets[i]
                if l[0] > 0.5:
                    h = q is not None and abs(q[1] - l[1]) * 160 < 12 and abs(q[2] - l[2]) * 120 < 12
                    hit["n"].append(h); hit["d"].append(l[5]); wrong += int(q is not None and not h)
                else:
                    nneg += 1; fa += int(q is not None)
            h, dist = np.array(hit["n"]), np.array(hit["d"]); lo, hi = wilson(h.sum(), len(h))
            b = [h[(dist >= u) & (dist < v)].mean() for u, v in ((0, 2), (2, 4), (4, 9))]
            res.setdefault(mp, {})[c] = dict(recall=float(h.mean()), lo=float(lo), hi=float(hi), n=len(h), by_dist=[float(z) for z in b],
                                             wrong=wrong / len(h), false_alarm=fa / nneg, n_neg=nneg)
            print(f"{c:10s} {100 * h.mean():5.1f} % [{100 * lo:.0f}-{100 * hi:.0f}] n={len(h)}  " +
                  "  ".join(f"{100 * z:4.0f}" for z in b) + f" | {100 * wrong / len(h):5.1f} % | {100 * fa / nneg:5.1f} % of {nneg}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
