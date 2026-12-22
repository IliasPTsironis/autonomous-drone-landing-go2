"""Table of monte_carlo.py results: python summary_s12.py a.json b.json ..."""
import json
import sys

import numpy as np

print(f"{'':22s} landed  accuracy   detect->touch  offset fwd/side (cm)  height err: median  >50 cm  lost  go-around  no contact")
for f in sys.argv[1:]:
    R = json.load(open(f)); n = len(R)
    ok = sum(r["result"] == "landed" for r in R); td = [r for r in R if "td_rel_xy_pad_cm" in r]
    con = ok + sum(r["result"] in ("missed_pad", "hit_ground", "slid_off") for r in R)
    X = np.array([r["td_rel_xy_pad_cm"] for r in td]) if td else np.full((1, 2), np.nan)
    t = [r["detect_to_land_s"] for r in td if r.get("detect_to_land_s") is not None] or [np.nan]
    z = np.array([r["max_z_err_cm"] for r in R])
    print(f"{f.split('/')[-1][:-5]:22s} {ok:3d}/{n:<3d} {100 * ok / max(con, 1):5.0f} %   {np.median(t):8.1f} s     {X[:, 0].mean():+5.2f} / {X[:, 1].mean():+5.2f}"
          f"        {np.median(z):8.0f}       {int((z > 50).sum()):4d}  {np.median([r['n_lost'] for r in R]):4.0f}  {sum(r.get('go_arounds', 0) for r in R):6d}   {n - con:6d}")
