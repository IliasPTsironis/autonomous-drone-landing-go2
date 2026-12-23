#!/usr/bin/env bash
# Step 15 - why did strong gusts go 63 -> 46 from v6.1 to v6.2? Fresh seeds 9000-9099, same for all four versions:
#   v61 | v62 | v62 with the old slope rule | v62 without the safety layer.   2 conditions x 4 x 100 episodes.
# Resumable: finished points are skipped.   Usage: bash run_s15.sh [workers]   (default 8)
set -u
V61=~/thesis/drone_sim_v61; V62=~/thesis/drone_sim_v62; DL=/mnt/c/Users/ilias/Downloads; W=${1:-8}
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
[ -d "$V61" ] && [ -d "$V62" ] || { echo "drone_sim_v61 / v62 not found"; exit 1; }
tar xzf "$DL/drone_sim_v62b_update.tar.gz" -C "$V62" || exit 1
B=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7)
run() { local dir=$1 name=$2; shift 2; local out="$V62/s15_$name.json"
  if [ -s "$out" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    ( cd "$dir" && python monte_carlo.py --dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" \
      --n 100 --first-seed 9000 --workers "$W" "${B[@]}" "$@" --out "$out" > "$V62/s15_$name.log" 2>&1 ) \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "$V62/s15_$name.log")" || { echo "   FAILED - see $V62/s15_$name.log"; return; }
  fi
  cp "$out" "$DL/"
}
for c in "wind1.5 --wind 1.5" "cam2fps --cam-transfer 0.50"; do
  set -- $c; n=$1; shift
  run "$V61" "${n}_v61"      "$@" --safety
  run "$V62" "${n}_v62"      "$@" --safety
  run "$V62" "${n}_v62slope" "$@" --safety --slope-wait 0
  run "$V62" "${n}_v62nosaf" "$@"
done
echo "== all done"
