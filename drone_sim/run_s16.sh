#!/usr/bin/env bash
# Step 16 - drone_sim_v6.3: steps aside when the camera is lost, and the vertical speed is checked against the IMU.
# New folder ~/thesis/drone_sim_v63 (copy of v62, which stays as it is), then 9 x 100 episodes.
# Resumable: finished points are skipped.   Usage: bash run_s16.sh [workers]   (default 8)
set -u
V62=~/thesis/drone_sim_v62; V63=~/thesis/drone_sim_v63; DL=/mnt/c/Users/ilias/Downloads; W=${1:-8}
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
if [ ! -d "$V63" ]; then
  mkdir -p "$V63" && cp "$V62"/*.py "$V62"/*.pt "$V62"/*.npy "$V62"/*.patch "$V62"/build_cffirmware.sh "$V63"/ \
    && ln -s ~/thesis/drone_sim_v5/recs "$V63/recs" || exit 1
fi
tar xzf "$DL/drone_sim_v63_update.tar.gz" -C "$V63" || exit 1
cd "$V63" || exit 1
echo "== drone_sim_v63 ready"
NEW=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 --safety)
run() { local name=$1 seed=$2; shift 2
  if [ -s "s16_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    python monte_carlo.py --dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" \
      --n 100 --first-seed "$seed" --workers "$W" "$@" --out "s16_$name.json" > "s16_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s16_$name.log")" || { echo "   FAILED - see s16_$name.log"; return; }
  fi
  cp "s16_$name.json" "$DL/"
}
# same flights as steps 14 and 15, for paired comparison
run final      6000 "${NEW[@]}"
run wind1.5    9000 "${NEW[@]}" --wind 1.5
run cam2fps    9000 "${NEW[@]}" --cam-transfer 0.50
run worst      4000 "${NEW[@]}" --wind 1.0 --cam-transfer 0.30
run f_camera   8000 "${NEW[@]}" --fault camera
run f_tof      8000 "${NEW[@]}" --fault tof
run f_tofstuck 8000 "${NEW[@]}" --fault tofstuck
run f_flowdeck 8000 "${NEW[@]}" --fault flowdeck
run f_radio    8000 "${NEW[@]}" --fault radio --link-loss onboard
python summary_s13.py s16_*.json | tee s16_summary.txt; cp s16_summary.txt "$DL/"
echo "== all done"
