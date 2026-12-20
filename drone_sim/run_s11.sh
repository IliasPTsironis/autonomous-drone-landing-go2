#!/usr/bin/env bash
# Step 11 - sensitivity analysis with --lost-timeout 1.6 (compare per seed with s9_*.json = 0.8 s).
# 100 episodes per point, seeds 4000-4099, robust recordings. Resumable: finished points are skipped.
# First packs the current code + recordings into Downloads/drone_now.tar.gz (read-only for the project folder).
# Usage: bash run_s11.sh [workers]   (default 8)
set -u
cd ~/thesis/drone_sim_v5 || exit 1
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
W=${1:-8}
DL=/mnt/c/Users/ilias/Downloads
echo "== packing code: $(date +%H:%M)"
tar --exclude='*.mp4' --exclude='*.tar.gz' --exclude='__pycache__' -czf "$DL/drone_now.part" -C ~/thesis drone_sim_v5 \
  && mv "$DL/drone_now.part" "$DL/drone_now.tar.gz" && ls -lh "$DL/drone_now.tar.gz"
N=$(ls recs/robust_n10_e*.npz 2>/dev/null | wc -l)
[ "$N" -eq 20 ] || { echo "Expected 20 recordings, found $N - stop"; exit 1; }
BASE=(--dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" --estimators surface --detector detector_v3.pt
      --n 100 --first-seed 4000 --workers "$W" --lost-timeout 1.6)
run() { local name=$1; shift
  if [ -s "s11_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    python monte_carlo.py "${BASE[@]}" "$@" --out "s11_$name.json" > "s11_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s11_$name.log")" \
      || { echo "   FAILED - see s11_$name.log"; return; }
  fi
  cp "s11_$name.json" "$DL/"
  [ -s "s9_$name.json" ] && { echo "################ $name"; python compare_runs.py "s9_$name.json" "s11_$name.json"; } >> s11_compare.txt 2>&1
}
rm -f s11_compare.txt
run wind1.0   --wind 1.0
run cam3fps   --cam-transfer 0.30
run worst     --wind 1.0 --cam-transfer 0.30
run wind1.5   --wind 1.5
run wind0.6   --wind 0.6
run cam5fps   --cam-transfer 0.20
cp s11_compare.txt "$DL/" 2>/dev/null
echo "== all done"
