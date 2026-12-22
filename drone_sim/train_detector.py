"""Tiny GO2 detector for the AI deck (GAP8-sized), trained on gen_dataset.py data.

Input : 1 x 120 x 160 grayscale image.
Output: a 15 x 20 grid (stride 8), per cell
        [objectness, dx, dy, log(distance)]
        objectness = "the robot's centre is in this cell", dx/dy = where in the
        cell (0..1), distance = camera-robot distance in metres.
A FOMO-style centre grid rather than boxes: the drone only needs the
direction to the robot (pixel -> bearing) and a rough distance.
The network uses only conv / depthwise conv / BatchNorm / ReLU, which the
GAP8 tool chain (NNTool, 8-bit) supports. ~10 k parameters.

  python train_detector.py --train data/train.npz --val data/val.npz --epochs 40
  -> detector.pt, detector.onnx, and a printed evaluation
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GH, GW, STRIDE = 15, 20, 8


def dw(cin, cout, s):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, s, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class GO2Net(nn.Module):
    def __init__(self, w=1.0):
        super().__init__()
        c = [int(round(x * w)) for x in (8, 16, 32, 32, 64, 64)]
        self.body = nn.Sequential(
            nn.Conv2d(1, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(inplace=True),  # 60x80
            dw(c[0], c[1], 2),            # 30x40
            dw(c[1], c[2], 2),            # 15x20
            dw(c[2], c[3], 1),
            dw(c[3], c[4], 1),
            dw(c[4], c[5], 1))
        self.head = nn.Conv2d(c[5], 4, 1)

    def forward(self, x):                 # x: N x 1 x 120 x 160, values 0..1
        return self.head(self.body(x - 0.5))


def targets(lab):
    """labels (N, 6) -> grid targets."""
    n = len(lab)
    obj = np.zeros((n, GH, GW), np.float32)
    reg = np.zeros((n, 3, GH, GW), np.float32)
    for i, (v, cx, cy, w, h, d) in enumerate(lab):
        if v < 0.5:
            continue
        gx, gy = cx * GW, cy * GH
        ix, iy = min(int(gx), GW - 1), min(int(gy), GH - 1)
        obj[i, iy, ix] = 1.0
        reg[i, :, iy, ix] = [gx - ix, gy - iy, np.log(max(d, 0.1))]
    return obj, reg


def augment(x, lab, rng, lab_mode=False):
    """Brightness / contrast / noise, and horizontal flip (label flipped too)."""
    x = x.astype(np.float32) / 255.0
    n = len(x)
    if lab_mode:                                   # exposure range of a real room: gamma and gain
        x = np.clip(x ** np.exp(rng.uniform(-0.6, 0.6, (n, 1, 1))) * np.exp(rng.uniform(-1.0, 0.4, (n, 1, 1))), 0, 1)
    a = rng.uniform(0.6, 1.4, (n, 1, 1)); b = rng.uniform(-0.15, 0.15, (n, 1, 1))
    x = np.clip(a * (x - 0.5) + 0.5 + b + rng.normal(0, 0.02, x.shape), 0, 1)
    lab = lab.copy()
    flip = rng.random(n) < 0.5
    x[flip] = x[flip, :, ::-1]
    lab[flip, 1] = 1.0 - lab[flip, 1]
    return x.astype(np.float32), lab


def loss_fn(out, obj, reg):
    logit = out[:, 0]
    # Focal-style weighting: one positive cell among 300.
    p = torch.sigmoid(logit)
    bce = F.binary_cross_entropy_with_logits(logit, obj, reduction="none")
    w = torch.where(obj > 0.5, 25.0 * (1 - p) ** 2, p ** 2)
    l_obj = (w * bce).sum() / max(1.0, float(obj.shape[0]))
    m = obj > 0.5
    if m.any():
        pr = torch.stack([torch.sigmoid(out[:, 1]), torch.sigmoid(out[:, 2]), out[:, 3]], 1)
        diff = (pr - reg).abs().permute(0, 2, 3, 1)[m]
        l_reg = diff[:, :2].sum(1).mean() + 0.5 * diff[:, 2].mean()
    else:
        l_reg = torch.zeros(())
    return l_obj + 2.0 * l_reg


@torch.no_grad()
def decode(out, thr=0.5):
    """-> list of (score, cx, cy (0..1), distance) or None per image."""
    res = []
    o = out.cpu().numpy()
    for k in range(len(o)):
        s = 1 / (1 + np.exp(-o[k, 0]))
        iy, ix = np.unravel_index(np.argmax(s), s.shape)
        if s[iy, ix] < thr:
            res.append(None)
            continue
        dx = 1 / (1 + np.exp(-o[k, 1, iy, ix])); dy = 1 / (1 + np.exp(-o[k, 2, iy, ix]))
        res.append((float(s[iy, ix]), (ix + dx) / GW, (iy + dy) / GH, float(np.exp(o[k, 3, iy, ix]))))
    return res


def evaluate(net, x, lab, thr=0.5, bs=256):
    net.eval()
    dets = []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(x[i:i + bs, None].astype(np.float32) / 255.0)
        dets += decode(net(xb), thr)
    vis = lab[:, 0] > 0.5
    tp = fp = fn = 0
    px_err, d_err = [], []
    by_dist = {}
    for d, l in zip(dets, lab):
        if l[0] > 0.5:
            bucket = min(int(l[5]), 7)
            hit = d is not None and abs(d[1] - l[1]) * 160 < 12 and abs(d[2] - l[2]) * 120 < 12
            by_dist.setdefault(bucket, []).append(hit)
            if hit:
                tp += 1
                px_err.append(np.hypot((d[1] - l[1]) * 324, (d[2] - l[2]) * 244))
                d_err.append(abs(d[3] - l[5]) / l[5])
            else:
                fn += 1
                if d is not None:
                    fp += 1
        elif d is not None:
            fp += 1
    r = {"recall": tp / max(1, vis.sum()), "false_pos_rate": fp / max(1, len(lab)),
         "px_err_median": float(np.median(px_err)) if px_err else None,
         "dist_err_median": float(np.median(d_err)) if d_err else None,
         "recall_by_distance_m": {f"{b}-{b + 1}": round(float(np.mean(v)), 2) for b, v in sorted(by_dist.items())}}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.npz")
    ap.add_argument("--val", default="data/val.npz")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--out", default="detector")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="start from these weights (.pt)")
    ap.add_argument("--lab", action="store_true", help="wider exposure augmentation (lab images)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    trs = [np.load(f) for f in args.train.split(",")]        # several files: a.npz,b.npz
    xtr = np.concatenate([t["images"] for t in trs]); ltr = np.concatenate([t["labels"] for t in trs])
    va = np.load(args.val)
    xva, lva = va["images"], va["labels"]
    net = GO2Net(args.width)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location="cpu")["state"])
    print(f"parameters: {sum(p.numel() for p in net.parameters())}  train {len(xtr)}  val {len(xva)}")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(xtr) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    for ep in range(args.epochs):
        net.train()
        perm = rng.permutation(len(xtr))
        tot = 0.0
        for i in range(0, len(xtr), args.bs):
            idx = perm[i:i + args.bs]
            x, lab = augment(xtr[idx], ltr[idx], rng, args.lab)
            obj, reg = targets(lab)
            out = net(torch.from_numpy(np.ascontiguousarray(x[:, None])))
            loss = loss_fn(out, torch.from_numpy(obj), torch.from_numpy(reg))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss) * len(idx)
        if ep % 5 == 4 or ep == args.epochs - 1:
            r = evaluate(net, xva, lva)
            print(f"epoch {ep + 1:3d}  loss {tot / len(xtr):.3f}  val recall {r['recall']:.2f}  "
                  f"false pos {r['false_pos_rate']:.3f}  px err {r['px_err_median']}  dist err {r['dist_err_median']}",
                  flush=True)
    r = evaluate(net, xva, lva)
    print("final:", r)
    torch.save({"state": net.state_dict(), "width": args.width}, args.out + ".pt")
    net.eval()
    print(f"saved {args.out}.pt")
    try:
        torch.onnx.export(net, torch.zeros(1, 1, 120, 160), args.out + ".onnx",
                          input_names=["image"], output_names=["grid"], opset_version=13, dynamo=False)
        print(f"saved {args.out}.onnx (for the GAP8 tool chain)")
    except Exception as e:      # onnx not installed: pip install onnx
        print("ONNX export skipped:", e)


if __name__ == "__main__":
    main()
