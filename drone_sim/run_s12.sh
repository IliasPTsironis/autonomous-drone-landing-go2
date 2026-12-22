#!/usr/bin/env bash
# Step 12 - drone_sim_v6: new height estimator, no forward lead, fps windows, new CNN + ghost guard.
# Creates ~/thesis/drone_sim_v6 (v5 stays untouched), waits for run_s11.sh to finish, then runs 9 x 100 landings.
# Resumable: finished points are skipped.   Usage: bash run_s12.sh [workers]   (default 8)
set -u
V5=~/thesis/drone_sim_v5; V6=~/thesis/drone_sim_v6; DL=/mnt/c/Users/ilias/Downloads; W=${1:-8}
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
if [ ! -d "$V6" ]; then
  mkdir -p "$V6" && cp "$V5"/*.py "$V5"/*.pt "$V5"/*.npy "$V5"/*.patch "$V5"/build_cffirmware.sh "$V6"/ && ln -s "$V5/recs" "$V6/recs" || exit 1
fi
tar xzf "$DL/drone_sim_v6_update.tar.gz" -C "$V6" || exit 1
cd "$V6" || exit 1
echo "== drone_sim_v6 ready"
while pgrep -f run_s11.sh > /dev/null; do echo "   waiting for run_s11.sh ($(date +%H:%M))"; sleep 120; done
NEW=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7)
OLD=(--estimators surface --lost-timeout 1.6 --fixed-windows --detector detector_v3.pt)
LAB=(--lab-floor wood --lab-objects around)
run() { local name=$1 seed=$2; shift 2
  if [ -s "s12_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    python monte_carlo.py --dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" \
      --n 100 --first-seed "$seed" --workers "$W" "$@" --out "s12_$name.json" > "s12_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s12_$name.log")" || { echo "   FAILED - see s12_$name.log"; return; }
  fi
  cp "s12_$name.json" "$DL/"
}
run final_old  6000 "${OLD[@]}"                                        # fresh seeds: v5 + 1.6 s
run final_new  6000 "${NEW[@]}"                                        # fresh seeds: v6
run lab_old    6000 "${OLD[@]}" "${LAB[@]}"                            # wooden floor, chairs, tables, people
run lab_new    6000 "${NEW[@]}" "${LAB[@]}"
run dim_old    6000 "${OLD[@]}" "${LAB[@]}" --lab-light dim            # the same in poor light
run dim_new    6000 "${NEW[@]}" "${LAB[@]}" --lab-light dim
run cam2fps    4000 "${NEW[@]}" --cam-transfer 0.50
run worst      4000 "${NEW[@]}" --wind 1.0 --cam-transfer 0.30
run wind1.5    4000 "${NEW[@]}" --wind 1.5
python summary_s12.py s12_*.json | tee s12_summary.txt; cp s12_summary.txt "$DL/"
echo "== all done"
