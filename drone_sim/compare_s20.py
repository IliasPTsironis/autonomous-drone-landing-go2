"""Observer (s20_obs_*.json) against the same code without it (s20_base_*.json), flight by flight. Usage: python compare_s20.py <folder>"""
import json, os, sys
from math import comb
import numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else "."
print("%-11s %5s | %-22s %-22s %-14s %-24s %s" % ("point", "pairs", "landed without -> with", "hit_ground", "McNemar p", "offset median [cm]", "detect->land median [s]"))
for n in ("final", "wind1.5", "worst", "cam2fps"):
    a, b = (os.path.join(d, "s20_%s_%s.json" % (k, n)) for k in ("base", "obs"))
    if not (os.path.exists(a) and os.path.exists(b)):
        print("%-11s missing" % n); continue
    A, B = ({r["seed"]: r for r in json.load(open(f))} for f in (a, b))
    S = sorted(set(A) & set(B))
    ok = lambda D, s: D[s]["result"] == "landed"
    up, dn = sum(ok(B, s) and not ok(A, s) for s in S), sum(ok(A, s) and not ok(B, s) for s in S)
    m = up + dn
    p = min(1.0, 2 * sum(comb(m, k) for k in range(min(up, dn) + 1)) / 2 ** m) if m else 1.0
    med = lambda D, k: np.median([D[s][k] for s in S if ok(D, s) and D[s].get(k) is not None] or [np.nan])
    hg = lambda D: sum(D[s]["result"] == "hit_ground" for s in S)
    print("%-11s %5d | %3d -> %-15d %3d -> %-15d %-14.2g %5.1f -> %-15.1f %5.1f -> %.1f" % (n, len(S), sum(ok(A, s) for s in S), sum(ok(B, s) for s in S),
          hg(A), hg(B), p, med(A, "offset_cm"), med(B, "offset_cm"), med(A, "detect_to_land_s"), med(B, "detect_to_land_s")))
