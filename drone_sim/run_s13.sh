#!/usr/bin/env bash
# Step 13 - drone_sim_v6.1: fixed height estimator + safety layer (safety.py) + deliberate faults.
# Creates ~/thesis/drone_sim_v61 from drone_sim_v6 (v6 stays untouched), then flies 9 x 100 episodes.
# Resumable: finished points are skipped.   Usage: bash run_s13.sh [workers]   (default 8)
set -u
V6=~/thesis/drone_sim_v6; V61=~/thesis/drone_sim_v61; DL=/mnt/c/Users/ilias/Downloads; W=${1:-8}
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
if [ ! -d "$V61" ]; then
  mkdir -p "$V61" && cp "$V6"/*.py "$V6"/*.pt "$V6"/*.npy "$V6"/*.patch "$V6"/build_cffirmware.sh "$V61"/ \
    && ln -s ~/thesis/drone_sim_v5/recs "$V61/recs" || exit 1
fi
tar xzf "$DL/drone_sim_v61_update.tar.gz" -C "$V61" || exit 1
cd "$V61" || exit 1
echo "== drone_sim_v61 ready"
NEW=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 --safety)
run() { local name=$1 seed=$2; shift 2
  if [ -s "s13_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    python monte_carlo.py --dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" \
      --n 100 --first-seed "$seed" --workers "$W" "$@" --out "s13_$name.json" > "s13_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s13_$name.log")" || { echo "   FAILED - see s13_$name.log"; return; }
  fi
  cp "s13_$name.json" "$DL/"
}
# 1) normal flights, same seeds as step 12: does the safety layer cost landings?
run final      6000 "${NEW[@]}"
run worst      4000 "${NEW[@]}" --wind 1.0 --cam-transfer 0.30
run wind1.5    4000 "${NEW[@]}" --wind 1.5
run cam2fps    4000 "${NEW[@]}" --cam-transfer 0.50
# 2) deliberate faults at a random moment of the search or the landing
run f_camera   7000 "${NEW[@]}" --fault camera
run f_tof      7000 "${NEW[@]}" --fault tof
run f_tofstuck 7000 "${NEW[@]}" --fault tofstuck
run f_radio    7000 "${NEW[@]}" --fault radio --link-loss onboard
run f_radio_fw 7000 "${NEW[@]}" --fault radio --link-loss firmware      # what the stock firmware does
python summary_s13.py s13_*.json | tee s13_summary.txt; cp s13_summary.txt "$DL/"
echo "== all done"
