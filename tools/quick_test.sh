#!/usr/bin/env bash
# Έλεγχος ορθής λειτουργίας του προσομοιωτή: δύο πτήσεις της έκδοσης 6.7 (σπόροι 15000, 15001).
# Αναμενόμενο: "landed 2/2". Δεν μεταβάλλονται αρχεία αποτελεσμάτων.
#   bash tools/quick_test.sh
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; T="${THESIS:-$HOME/thesis}"
VENV="${VENV:-$T/phase_guided_terrain_traversal/.venv}"
FW="${FW:-$T/crazyflie-firmware/build}"; MEN="${MENAGERIE:-$T/mujoco_menagerie}"
[ -f "$VENV/bin/activate" ] || { echo "Λείπει το περιβάλλον Python: $VENV (docs/installation.md, βήμα 1)"; exit 1; }
[ -d "$FW" ] || { echo "Λείπει το firmware: $FW (docs/installation.md, βήμα 3)"; exit 1; }
[ -d "$MEN/unitree_go2" ] || { echo "Λείπει το mujoco_menagerie: $MEN (docs/installation.md, βήμα 2)"; exit 1; }
source "$VENV/bin/activate"
export PYTHONPATH="$FW:${PYTHONPATH:-}" MUJOCO_GL="${MUJOCO_GL:-egl}"
cd "$HERE/drone_sim" || exit 1
OUT="$(mktemp -d)"
python monte_carlo.py --menagerie "$MEN" --dynamics cf --camera realistic \
  --go2-recording "../data/recordings/robust_n10/robust_n10_e*.npz" --n 2 --first-seed 15000 --workers 2 \
  --estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 \
  --safety --dob 0.8 --tilt-bias 0.5 --out "$OUT/quick_test.json" > "$OUT/quick_test.log" 2>&1
grep -m1 '^landed' "$OUT/quick_test.log" || { echo "Αποτυχία. Τελευταίες γραμμές:"; tail -20 "$OUT/quick_test.log"; exit 1; }
