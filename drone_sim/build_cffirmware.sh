#!/usr/bin/env bash
# Builds the official Python binding of crazyflie-firmware (cffirmware) for THIS python/venv.
# Run once, inside the venv you use for drone_sim:
#   source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate
#   ./build_cffirmware.sh            # clones into ~/thesis/crazyflie-firmware
# Then add the printed folder to PYTHONPATH (the script prints the exact line).
set -euo pipefail
DEST="${1:-$HOME/thesis/crazyflie-firmware}"
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMIT=654832287780a9cd572f4585e126c83653ca4017   # firmware version used for the thesis results

for tool in gcc make git; do
  command -v "$tool" >/dev/null || { echo "Missing $tool. Run: sudo apt install build-essential git python3-dev"; exit 1; }
done
python - <<'EOF' || { echo "Missing Python headers. Run: sudo apt install python3-dev"; exit 1; }
import sysconfig, os, sys
sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")) else 1)
EOF

python -m pip install -q swig setuptools numpy 2>/dev/null || uv pip install -q swig setuptools numpy || { echo "Cannot install swig: no pip and no uv in this venv"; exit 1; }

if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/bitcraze/crazyflie-firmware.git "$DEST"
fi
cd "$DEST"
git fetch -q origin "$COMMIT" 2>/dev/null || true
git checkout -q "$COMMIT"
git submodule update --init --depth 1 vendor/CMSIS
git apply --check "$HERE/cffirmware_sim.patch" 2>/dev/null && git apply "$HERE/cffirmware_sim.patch" || echo "(patch already applied)"
make cf2_defconfig > /dev/null
make bindings_python > build_bindings.log 2>&1 || { tail -20 build_bindings.log; exit 1; }
python -c "import sys; sys.path.insert(0, 'build'); import cffirmware; cffirmware.controllerPidInit(); print('cffirmware OK')"
echo
echo "Add this line to ~/.bashrc (or run it in every new terminal):"
echo "  export PYTHONPATH=$DEST/build:\$PYTHONPATH"
