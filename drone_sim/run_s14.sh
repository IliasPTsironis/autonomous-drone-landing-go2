#!/usr/bin/env bash
# Step 14 - drone_sim_v6.2: fixes for the hard hits of step 13 (false touchdown in the air, frozen ToF, beam on the side of the robot).
# Creates ~/thesis/drone_sim_v62 from drone_sim_v61 (v61 stays untouched), then flies 9 x 100 episodes.
# Resumable: finished points are skipped.   Usage: bash run_s14.sh [workers]   (default 8)
set -u
V61=~/thesis/drone_sim_v61; V62=~/thesis/drone_sim_v62; DL=/mnt/c/Users/ilias/Downloads; W=${1:-8}
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
if [ ! -d "$V62" ]; then
  mkdir -p "$V62" && cp "$V61"/*.py "$V61"/*.pt "$V61"/*.npy "$V61"/*.patch "$V61"/build_cffirmware.sh "$V62"/ \
    && ln -s ~/thesis/drone_sim_v5/recs "$V62/recs" || exit 1
fi
tar xzf "$DL/drone_sim_v62_update.tar.gz" -C "$V62" || exit 1
cd "$V62" || exit 1
echo "== drone_sim_v62 ready"
NEW=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 --safety)
run() { local name=$1 seed=$2; shift 2
  if [ -s "s14_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    python monte_carlo.py --dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" \
      --n 100 --first-seed "$seed" --workers "$W" "$@" --out "s14_$name.json" > "s14_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s14_$name.log")" || { echo "   FAILED - see s14_$name.log"; return; }
  fi
  cp "s14_$name.json" "$DL/"
}
# 1) normal flights, same seeds as steps 12 and 13
run final      6000 "${NEW[@]}"
run worst      4000 "${NEW[@]}" --wind 1.0 --cam-transfer 0.30
run wind1.5    4000 "${NEW[@]}" --wind 1.5
run cam2fps    4000 "${NEW[@]}" --cam-transfer 0.50
# 2) deliberate faults, fresh seeds
run f_camera   8000 "${NEW[@]}" --fault camera
run f_tof      8000 "${NEW[@]}" --fault tof                              # laser dead
run f_tofstuck 8000 "${NEW[@]}" --fault tofstuck                         # laser frozen on one value
run f_flowdeck 8000 "${NEW[@]}" --fault flowdeck                         # laser and flow camera dead
run f_radio    8000 "${NEW[@]}" --fault radio --link-loss onboard
python summary_s13.py s14_*.json | tee s14_summary.txt; cp s14_summary.txt "$DL/"
echo "== all done"
