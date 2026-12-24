#!/usr/bin/env bash
# Step 17 - FINAL benchmark: drone_sim_v6.4 (v6.3 + fix of the fall at take-off) against v5, all on fresh seeds.
# New folder ~/thesis/drone_sim_v64 (copy of v63, which stays as it is), then 11 x 100 episodes of v6.4 and 6 x 100 of v5.
# Resumable: finished points are skipped.   Usage: bash run_s17.sh [workers]   (default 8)
set -u
V63=~/thesis/drone_sim_v63; V64=~/thesis/drone_sim_v64; DL=/mnt/c/Users/ilias/Downloads; W=${1:-8}
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
if [ ! -d "$V64" ]; then
  mkdir -p "$V64" && cp "$V63"/*.py "$V63"/*.pt "$V63"/*.npy "$V63"/*.patch "$V63"/build_cffirmware.sh "$V64"/ \
    && ln -s ~/thesis/drone_sim_v5/recs "$V64/recs" || exit 1
fi
tar xzf "$DL/drone_sim_v64_update.tar.gz" -C "$V64" || exit 1
cd "$V64" || exit 1
echo "== drone_sim_v64 ready"
NEW=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 --safety)
run() { local name=$1 seed=$2; shift 2
  if [ -s "s17_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    python monte_carlo.py --dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" \
      --n 100 --first-seed "$seed" --workers "$W" "$@" --out "s17_$name.json" > "s17_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s17_$name.log")" || { echo "   FAILED - see s17_$name.log"; return; }
  fi
  cp "s17_$name.json" "$DL/"
}
OLD=(--estimators surface --lost-timeout 1.6 --fixed-windows --detector detector_v3.pt)
LAB=(--lab-floor wood --lab-objects around)
# 1) v6.4, normal flights
run final      12000 "${NEW[@]}"
run lab        12000 "${NEW[@]}" "${LAB[@]}"
run labdim     12000 "${NEW[@]}" "${LAB[@]}" --lab-light dim
run worst      12000 "${NEW[@]}" --wind 1.0 --cam-transfer 0.30
run wind1.5    12000 "${NEW[@]}" --wind 1.5
run cam2fps    12000 "${NEW[@]}" --cam-transfer 0.50
# 2) v6.4, deliberate faults
run f_camera   12000 "${NEW[@]}" --fault camera
run f_tof      12000 "${NEW[@]}" --fault tof
run f_tofstuck 12000 "${NEW[@]}" --fault tofstuck
run f_flowdeck 12000 "${NEW[@]}" --fault flowdeck
run f_radio    12000 "${NEW[@]}" --fault radio --link-loss onboard
# 3) v5 on the same normal flights ("before")
run old_final   12000 "${OLD[@]}"
run old_lab     12000 "${OLD[@]}" "${LAB[@]}"
run old_labdim  12000 "${OLD[@]}" "${LAB[@]}" --lab-light dim
run old_worst   12000 "${OLD[@]}" --wind 1.0 --cam-transfer 0.30
run old_wind1.5 12000 "${OLD[@]}" --wind 1.5
run old_cam2fps 12000 "${OLD[@]}" --cam-transfer 0.50
python summary_s13.py s17_*.json | tee s17_summary.txt; cp s17_summary.txt "$DL/"
echo "== all done"
