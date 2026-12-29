#!/bin/bash
# s23: IS IT THE TILT?  Control for run_s22.sh. Same seeds, terrains and drone (v6.7, frozen), normal wind.
# The recordings of s22 (stress conditions) are edited so that ONLY the tilt of the back changes:
#   flat   : path of pgtt under stress, roll and pitch removed      -> compare with s22_pgttS_normal
#   tilt05 : path of robust under stress + half the tilt of pgtt     -> compare with s22_robustS_normal
#   tilt10 : path of robust under stress + the full tilt of pgtt     -> compare with s22_robustS_normal
# Resumable.  Usage (inside tmux): bash run_s23.sh [workers]
set -u
V67=~/thesis/drone_sim_v67; DL=${DL:-/mnt/c/Users/ilias/Downloads}; W=${1:-8}; N=${N:-100}
[ -n "${TMUX:-}" ] || { echo "not inside tmux - stop. First run: tmux new -s s23"; exit 1; }
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
cd "$V67" || exit 1
pgrep -f "python monte_carlo.py" >/dev/null && { echo "another measurement is running - stop"; exit 1; }
grep -q "def _dob" dyn_drone.py && grep -q "^PAD_TOP_Z = 0.092" sim_scene.py || { echo "wrong files - stop"; exit 1; }
[ -s s22_pgttS_normal.json ] && [ -s s22_robustS_normal.json ] || { echo "results of run_s22.sh are missing - stop"; exit 1; }
unset GUARD
mkdir -p recs_s23
python - <<'P' || { echo "editing the recordings failed - stop"; exit 1; }
import glob, os, re
import numpy as np
def mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0); w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2], -1)
conj = lambda q: q * np.array([1, -1, -1, -1.0])
def split(q):                       # q = yaw * tilt (tilt: about a horizontal axis)
    y = np.stack([q[:, 0], 0*q[:, 0], 0*q[:, 0], q[:, 3]], -1); y /= np.linalg.norm(y, axis=1, keepdims=True)
    return y, mul(conj(y), q)
def scale(r, k):                    # k times the tilt angle, same axis
    r = r * np.where(r[:, :1] < 0, -1, 1); ang = 2 * np.arccos(np.clip(r[:, 0], -1, 1)); s = np.sin(ang / 2)
    ax = r[:, 1:] / np.maximum(s, 1e-9)[:, None]
    return np.concatenate([np.cos(k*ang/2)[:, None], ax * np.sin(k*ang/2)[:, None]], 1)
deg = lambda q: np.degrees(np.arccos(np.clip(1 - 2*(q[:, 1]**2 + q[:, 2]**2), -1, 1)))
def save(rec, q, tag, e):
    d = {k: rec[k] for k in rec.files}; d["qpos"] = rec["qpos"].copy(); d["qpos"][:, 3:7] = q
    t = deg(q).astype(rec["tilt"].dtype); t[-1] = rec["tilt"][-1]          # the last sample tells the simulator whether the GO2 fell
    d["tilt"] = t; np.savez_compressed("recs_s23/%s_e%s.npz" % (tag, e), **d); return t[:-1].mean()
M = {}
for f in sorted(glob.glob("recs_s22/pgttS_e*.npz")):
    e = re.search(r"_e(\d+)\.npz", f).group(1)
    P, R = np.load(f), np.load("recs_s22/robustS_e%s.npz" % e)
    yp, tp = split(P["qpos"][:, 3:7]); yr, _ = split(R["qpos"][:, 3:7])
    M.setdefault("pgttS", []).append(P["tilt"].mean()); M.setdefault("robustS", []).append(R["tilt"].mean())
    M.setdefault("flat", []).append(save(P, yp, "flat", e))
    n = len(tp) - (int(2 / float(P["dt"])) if P["tilt"][-1] > 45 else 0)   # without the last 2 s before a fall
    i = np.arange(len(yr)) % (2 * n - 2); i = np.where(i < n, i, 2 * n - 2 - i)   # shorter than needed: play it back and forth
    for k, tag in ((0.5, "tilt05"), (1.0, "tilt10")):
        M.setdefault(tag, []).append(save(R, mul(yr, scale(tp[i], k)), tag, e))
print("== mean tilt of the back:", ", ".join("%s %.1f" % (k, np.mean(v)) for k, v in M.items()), "deg")
P
echo "== edited recordings ready: $(ls recs_s23/*.npz | wc -l)"
OBS=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 --safety --dob 0.8 --tilt-bias 0.5)
for m in flat tilt10 tilt05; do
  if [ -s "s23_$m.json" ]; then echo "== $m: already done"; else
    echo "== $m: started $(date +%H:%M)"
    python monte_carlo.py --dynamics cf --camera realistic --go2-recording "recs_s23/${m}_e*.npz" --n "$N" --first-seed 15000 \
      --workers "$W" "${OBS[@]}" --out "s23_$m.json" > "s23_$m.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s23_$m.log")" || { echo "   FAILED - see s23_$m.log"; continue; }
  fi
  cp "s23_$m.json" "$DL/"
done
python - <<'P' 2>&1 | tee s23_summary.txt
import json, os
from collections import Counter
from math import comb
import numpy as np
def load(f): return {r["seed"]: r for r in json.load(open(f))} if os.path.exists(f) else None
ok = lambda r: r["result"] == "landed"; env = lambda r: r["go2_rec"].split("_e")[-1]
D = {"pgttS": load("s22_pgttS_normal.json"), "flat": load("s23_flat.json"), "robustS": load("s22_robustS_normal.json"), "tilt05": load("s23_tilt05.json"), "tilt10": load("s23_tilt10.json")}
name = {"pgttS": "pgtt path, its own tilt", "flat": "pgtt path, no tilt", "robustS": "robust path, its own tilt", "tilt05": "robust path, 1/2 pgtt tilt", "tilt10": "robust path, full pgtt tilt"}
for k, d in D.items():
    if d is None: print(k, "missing"); continue
    t = [r["detect_to_land_s"] for r in d.values() if ok(r)] or [np.nan]
    print("%-28s landed %3d/%d  time %5.1f s  %s" % (name[k], sum(map(ok, d.values())), len(d), np.median(t), dict(Counter(r["result"] for r in d.values() if not ok(r)))))
print(); rng = np.random.default_rng(0)
for a, b in (("pgttS", "flat"), ("robustS", "tilt05"), ("robustS", "tilt10")):
    A, B = D[a], D[b]
    if A is None or B is None: continue
    S = sorted(set(A) & set(B)); up = sum(ok(B[k]) and not ok(A[k]) for k in S); dn = sum(ok(A[k]) and not ok(B[k]) for k in S); m = up + dn
    p = min(1.0, 2 * sum(comb(m, k) for k in range(min(up, dn) + 1)) / 2 ** m) if m else 1.0
    E = sorted({env(A[k]) for k in S}); d = np.array([sum(int(ok(B[k])) - int(ok(A[k])) for k in S if env(A[k]) == e) for e in E], float)
    z = (rng.choice([-1, 1], (20000, len(d))) * d).sum(1); q = (1 + (abs(z) >= abs(d.sum()) - 1e-9).sum()) / 20001
    print("%-28s -> %-28s %3d -> %3d (+%d/-%d) McNemar p=%.2g, per terrain p=%.2g" % (name[a], name[b], sum(ok(A[k]) for k in S), sum(ok(B[k]) for k in S), up, dn, p, q))
P
cp s23_summary.txt "$DL/"; echo "== all done $(date +%H:%M)"
