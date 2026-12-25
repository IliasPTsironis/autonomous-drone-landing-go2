#!/usr/bin/env bash
# Step 18 - FINAL benchmark: v6.5 = v6.4 with the landing base at its CAD height (92 mm instead of 75), against v5, fresh seeds.
# New folder ~/thesis/drone_sim_v65 (copy of v63, which stays as it is), then 11 x 100 episodes of v6.5 and 6 x 100 of v5.
# Resumable: finished points are skipped.   Usage: bash run_s18.sh [workers]   (default 8)
set -u
V63=~/thesis/drone_sim_v63; V65=~/thesis/drone_sim_v65; DL=/mnt/c/Users/ilias/Downloads; W=${1:-8}
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
if [ ! -d "$V65" ]; then
  mkdir -p "$V65" && cp "$V63"/*.py "$V63"/*.pt "$V63"/*.npy "$V63"/*.patch "$V63"/build_cffirmware.sh "$V65"/ \
    && ln -s ~/thesis/drone_sim_v5/recs "$V65/recs" || exit 1
fi
tar xzf "$DL/drone_sim_v65_update.tar.gz" -C "$V65" || exit 1
cd "$V65" || exit 1
grep -q "^PAD_TOP_Z = 0.092" sim_scene.py || { echo "base height is not 92 mm - stop"; exit 1; }
echo "== drone_sim_v65 ready, base at 92 mm"
NEW=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 --safety)
run() { local name=$1 seed=$2; shift 2
  if [ -s "s18_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    python monte_carlo.py --dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" \
      --n 100 --first-seed "$seed" --workers "$W" "$@" --out "s18_$name.json" > "s18_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s18_$name.log")" || { echo "   FAILED - see s18_$name.log"; return; }
  fi
  cp "s18_$name.json" "$DL/"
}
OLD=(--estimators surface --lost-timeout 1.6 --fixed-windows --detector detector_v3.pt)
LAB=(--lab-floor wood --lab-objects around)
# 1) v6.5, normal flights
run final      12000 "${NEW[@]}"
run lab        12000 "${NEW[@]}" "${LAB[@]}"
run labdim     12000 "${NEW[@]}" "${LAB[@]}" --lab-light dim
run worst      12000 "${NEW[@]}" --wind 1.0 --cam-transfer 0.30
run wind1.5    12000 "${NEW[@]}" --wind 1.5
run cam2fps    12000 "${NEW[@]}" --cam-transfer 0.50
# 2) v6.5, deliberate faults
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
python summary_s13.py s18_*.json | tee s18_summary.txt; cp s18_summary.txt "$DL/"
echo "== all done"
