#!/usr/bin/env bash
# Step 20: v6.7 = v6.6 + disturbance observer over the robot (--dob 0.8), against the same code without it.
# Fresh seeds 15000-15099 (never used in development). New folder; v6.5 and v6.6 stay as they are.
# Start it AFTER run_s19.sh has finished (both need all the cores).
# Resumable: finished points are skipped.   Usage: bash run_s20.sh [workers]   (default 8)
set -u
V66=~/thesis/drone_sim_v66; V67=~/thesis/drone_sim_v67; DL=/mnt/c/Users/ilias/Downloads; W=${1:-8}
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
[ -d "$V66" ] || { echo "drone_sim_v66 not found: run run_s19.sh first"; exit 1; }
if [ ! -d "$V67" ]; then
  mkdir -p "$V67" && cp "$V66"/*.py "$V66"/*.pt "$V66"/*.npy "$V66"/*.patch "$V66"/build_cffirmware.sh "$V67"/ \
    && ln -s ~/thesis/drone_sim_v5/recs "$V67/recs" || exit 1
fi
tar xzf "$DL/drone_sim_v67_update.tar.gz" -C "$V67" || exit 1
cd "$V67" || exit 1
grep -q "def _dob" dyn_drone.py && grep -q "def _outside" mission.py || { echo "wrong files - stop"; exit 1; }
echo "== drone_sim_v67 ready"
BASE=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 --safety)
OBS=(--dob 0.8 --tilt-bias 0.5)
run() { local name=$1; shift
  if [ -s "s20_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    python monte_carlo.py --dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" \
      --n 100 --first-seed 15000 --workers "$W" "${BASE[@]}" "$@" --out "s20_$name.json" > "s20_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s20_$name.log")" || { echo "   FAILED - see s20_$name.log"; return; }
  fi
  cp "s20_$name.json" "$DL/"
}
run obs_wind1.5    "${OBS[@]}" --wind 1.5
run base_wind1.5   --wind 1.5
run obs_final      "${OBS[@]}"
run base_final
run obs_worst      "${OBS[@]}" --wind 1.0 --cam-transfer 0.30
run base_worst     --wind 1.0 --cam-transfer 0.30
run obs_cam2fps    "${OBS[@]}" --cam-transfer 0.50
run base_cam2fps   --cam-transfer 0.50
run obs_f_flowdeck "${OBS[@]}" --fault flowdeck
run obs_f_camera   "${OBS[@]}" --fault camera
python compare_s20.py . | tee s20_summary.txt; python summary_s13.py s20_obs_f_*.json | tee -a s20_summary.txt
cp s20_summary.txt "$DL/"
echo "== all done"
