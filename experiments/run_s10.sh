#!/usr/bin/env bash
# Step 10 - landing-phase improvements vs s9_base. 100 episodes, seeds 4000-4099, robust recordings. Resumable.
set -u
W=${1:-8}
BASE=(--dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" --estimators surface --detector detector_v3.pt
      --n 100 --first-seed 4000 --workers "$W")
run() { local name=$1; shift
  if [ -s "s10_$name.json" ]; then echo "== $name: already done"; return; fi
  echo "== $name: started $(date +%H:%M)"
  python monte_carlo.py "${BASE[@]}" "$@" --out "s10_$name.json" > "s10_$name.log" 2>&1 \
    && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s10_$name.log")" || echo "   FAILED - see s10_$name.log"
}
run trail0.03        --trail 0.03
run lost1.6          --lost-timeout 1.6
run trail0.03_lost1.6 --trail 0.03 --lost-timeout 1.6
echo "== all done"
