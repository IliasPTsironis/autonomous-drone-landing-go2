#!/usr/bin/env bash
# Step 9 - sensitivity analysis + step 7 re-check. 100 episodes per point, seeds 4000-4099, full system
# (CNN detector_v3 + ArUco, physics + firmware + realistic camera). Baseline = s9_base (wind 0.3 m/s, ~9 fps).
# Resumable: a point whose JSON exists is skipped.
# Usage:  bash run_s9.sh [workers]        (default 8)
set -u
W=${1:-8}
BASE=(--dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" --estimators surface --detector detector_v3.pt
      --n 100 --first-seed 4000 --workers "$W")
run() {  # name, extra args...
  local name=$1; shift
  if [ -s "s9_$name.json" ]; then echo "== $name: already done, skipping"; return; fi
  echo "== $name: started $(date +%H:%M)"
  python monte_carlo.py "${BASE[@]}" "$@" --out "s9_$name.json" > "s9_$name.log" 2>&1 \
    && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s9_$name.log")" \
    || echo "   FAILED - see s9_$name.log"
}
run base
run wind0.0   --wind 0.0
run wind0.6   --wind 0.6
run wind1.0   --wind 1.0
run cam5fps   --cam-transfer 0.20
run cam3fps   --cam-transfer 0.30
run imm_q015  --imm-q-scale 0.15
# stress points (breaking point)
run wind1.5   --wind 1.5
run cam2fps   --cam-transfer 0.50
run worst     --wind 1.0 --cam-transfer 0.30
run nodet     --no-detector
echo "== all done. Next:  python plot_s9.py"
