#!/usr/bin/env bash
# Step 19 - v6.6 = v6.5 with a better rule for false CNN targets (ghost_guard), on fresh seeds 13000-13099.
# New folder ~/thesis/drone_sim_v66 (copy of v65, which stays as it is). 4 x 100 episodes.
# Resumable: finished points are skipped.   Usage: bash run_s19.sh [workers]   (default 8)
set -u
V65=~/thesis/drone_sim_v65; V66=~/thesis/drone_sim_v66; DL=/mnt/c/Users/ilias/Downloads; W=${1:-8}
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate || exit 1
if [ ! -d "$V66" ]; then
  mkdir -p "$V66" && cp "$V65"/*.py "$V65"/*.pt "$V65"/*.npy "$V65"/*.patch "$V65"/build_cffirmware.sh "$V66"/ \
    && ln -s ~/thesis/drone_sim_v5/recs "$V66/recs" || exit 1
fi
tar xzf "$DL/drone_sim_v66_update.tar.gz" -C "$V66" || exit 1
cd "$V66" || exit 1
grep -q "def _outside" mission.py && grep -q "^PAD_TOP_Z = 0.092" sim_scene.py || { echo "wrong files - stop"; exit 1; }
echo "== drone_sim_v66 ready"
NEW=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 --safety)
LAB=(--lab-floor wood --lab-objects around)
run() { local name=$1; shift
  if [ -s "s19_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    python monte_carlo.py --dynamics cf --camera realistic --go2-recording "recs/robust_n10_e*.npz" \
      --n 100 --first-seed 13000 --workers "$W" "${NEW[@]}" "$@" --out "s19_$name.json" > "s19_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s19_$name.log")" || { echo "   FAILED - see s19_$name.log"; return; }
  fi
  cp "s19_$name.json" "$DL/"
}
run lab    "${LAB[@]}"
run labdim "${LAB[@]}" --lab-light dim
run final
GUARD=old run lab_oldrule "${LAB[@]}"
python summary_s13.py s19_*.json | tee s19_summary.txt; cp s19_summary.txt "$DL/"
echo "== all done"
