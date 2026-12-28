#!/bin/bash
# LAST measurement of the ArUco version: what run_s20.sh did not cover. Code v6.7 exactly as it is, nothing is changed.
# Same seeds as run_s20.sh (15000-15099), so all v6.7 numbers come from the same 100 scenarios.
# Resumable: finished points are skipped.   Usage (inside tmux): bash run_s21.sh [workers]   (default 8)
set -u
V67=~/thesis/drone_sim_v67; DL=${DL:-/mnt/c/Users/ilias/Downloads}; W=${1:-8}
[ -n "${TMUX:-}" ] || { echo "not inside tmux - stop. First run: tmux new -s s21"; exit 1; }
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
cd "$V67" || exit 1
pgrep -f "python monte_carlo.py" >/dev/null && { echo "another measurement is running - stop"; exit 1; }
grep -q "def _dob" dyn_drone.py && grep -q "def _outside" mission.py && grep -q "^PAD_TOP_Z = 0.092" sim_scene.py || { echo "wrong files - stop"; exit 1; }
unset GUARD
echo "== drone_sim_v67 ready, Ubuntu running since $(ps -o lstart= -p 1)"
BASE=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 --safety)
OBS=(--dob 0.8 --tilt-bias 0.5)
LAB=(--lab-floor wood --lab-objects around)
run() { local name=$1; shift
  if [ -s "s21_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    python monte_carlo.py --dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" \
      --n 100 --first-seed 15000 --workers "$W" "${BASE[@]}" "$@" --out "s21_$name.json" > "s21_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s21_$name.log")" || { echo "   FAILED - see s21_$name.log"; return; }
  fi
  cp "s21_$name.json" "$DL/"
}
run obs_lab        "${OBS[@]}" "${LAB[@]}"
run obs_labdim     "${OBS[@]}" "${LAB[@]}" --lab-light dim
run obs_f_tof      "${OBS[@]}" --fault tof
run obs_f_tofstuck "${OBS[@]}" --fault tofstuck
run obs_f_radio    "${OBS[@]}" --fault radio --link-loss onboard
run base_lab       "${LAB[@]}"
run base_labdim    "${LAB[@]}" --lab-light dim
{ python - <<'P'
import json, os
from math import comb
import numpy as np
print("%-8s %5s | %-22s %-12s %-10s %-20s %s" % ("point", "pairs", "landed without -> with", "hit_ground", "McNemar p", "offset median [cm]", "detect->land median [s]"))
for n in ("lab", "labdim"):
    f = ["s21_%s_%s.json" % (k, n) for k in ("base", "obs")]
    if not all(map(os.path.exists, f)):
        print("%-8s missing" % n); continue
    A, B = ({r["seed"]: r for r in json.load(open(x))} for x in f)
    S = sorted(set(A) & set(B)); ok = lambda D, s: D[s]["result"] == "landed"
    up = sum(ok(B, s) and not ok(A, s) for s in S); dn = sum(ok(A, s) and not ok(B, s) for s in S); m = up + dn
    p = min(1.0, 2 * sum(comb(m, k) for k in range(min(up, dn) + 1)) / 2 ** m) if m else 1.0
    med = lambda D, k: np.median([D[s][k] for s in S if ok(D, s) and D[s].get(k) is not None] or [np.nan])
    hg = lambda D: sum(D[s]["result"] == "hit_ground" for s in S)
    print("%-8s %5d | %3d -> %3d (+%d/-%d)%s %d -> %-7d %-10.2g %4.1f -> %-11.1f %5.1f -> %.1f" % (n, len(S), sum(ok(A, s) for s in S), sum(ok(B, s) for s in S), up, dn, " " * 4,
          hg(A), hg(B), p, med(A, "offset_cm"), med(B, "offset_cm"), med(A, "detect_to_land_s"), med(B, "detect_to_land_s")))
P
python summary_s13.py s21_*.json; } 2>&1 | tee s21_summary.txt
cp s21_summary.txt "$DL/"
echo "== all done"
