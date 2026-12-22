"""Safety table of monte_carlo.py results: python summary_s13.py a.json b.json ..."""
import json
import sys

import numpy as np

print(f"{'':20s} landed  missed  safe floor landing  hard hit  no end   hardest touch (m/s)  why it gave up")
for f in sys.argv[1:]:
    R = json.load(open(f)); c = lambda *k: sum(r["result"] in k for r in R)
    v = [r["impact_v"] for r in R if r.get("impact_v") is not None]
    why = {}
    for r in R:
        if r.get("safety_reason"):
            why[r["safety_reason"]] = why.get(r["safety_reason"], 0) + 1
    print(f"{f.split('/')[-1][:-5]:20s} {c('landed'):4d}    {c('missed_pad', 'slid_off'):4d}    {c('safe_landed'):10d}       {c('hit_ground'):6d}  {c('timeout', 'recording_end', 'go2_fell'):6d}"
          f"       {max(v) if v else float('nan'):10.2f}           {why}")
    for r in R:
        if r["result"] == "hit_ground":
            print("      hard:", {k: r.get(k) for k in ("seed", "t_land", "impact_v", "impact_on", "impact_tilt_deg", "go_arounds", "safety_reason", "t_fault")})
