#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Εγκατάσταση του περιβάλλοντος Python και του αποθετηρίου βάδισης σε Ubuntu ή WSL2.
#
#     bash tools/setup_environment.sh
#
# Μεταβλητές:
#     WORKDIR    ριζικός φάκελος (προεπιλογή ~/thesis)
#     REPO_URL   αποθετήριο βάδισης
#     BRANCH     κλάδος (προεπιλογή level-climb)
#
# Η επανάληψη είναι ασφαλής: υπάρχοντα αρχεία δεν διαγράφονται.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/IliasPTsironis/phase_guided_terrain_traversal.git}"
BRANCH="${BRANCH:-level-climb}"
WORKDIR="${WORKDIR:-$HOME/thesis}"
REPO_DIR="$WORKDIR/phase_guided_terrain_traversal"
PYTHON_VERSION="3.12"
JAX_VERSION="0.8.0"

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
note() { printf '    %s\n' "$*"; }
warn() { printf '\033[33m    ΠΡΟΣΟΧΗ: %s\033[0m\n' "$*"; }

SUDO="sudo"
if [ "$(id -u)" = "0" ]; then SUDO=""; fi

case "$(pwd -P)" in
  /mnt/[a-z]/*) warn "Ο τρέχων φάκελος ανήκει στα Windows. Η εγκατάσταση γίνεται στο $WORKDIR, στο σύστημα αρχείων του Linux." ;;
esac

# --- 1. Πακέτα συστήματος ---------------------------------------------------
step "1/7  Πακέτα συστήματος (git, βιβλιοθήκες OpenGL για το παράθυρο του MuJoCo)"
$SUDO apt-get update -y
$SUDO apt-get install -y git curl ca-certificates \
  libgl1 libegl1 libglx-mesa0 libxrandr2 libxinerama1 libxcursor1 libxi6 libxkbcommon0

# --- 2. Έλεγχος κάρτας γραφικών ---------------------------------------------
step "2/7  Έλεγχος κάρτας γραφικών NVIDIA"
HAS_GPU=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  HAS_GPU=1
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/    /'
else
  warn "Η εντολή nvidia-smi δεν είναι διαθέσιμη."
  note "Εγκαθίσταται JAX για CPU: είναι δυνατή η εκτέλεση των πολιτικών, όχι η εκπαίδευση."
  note "Σε WSL2 απαιτείται ενημερωμένος οδηγός NVIDIA στα Windows και εκτέλεση του 'wsl --update'."
fi

# --- 3. uv (διαχείριση Python) ----------------------------------------------
step "3/7  Διαχειριστής περιβάλλοντος uv (Python $PYTHON_VERSION)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version | sed 's/^/    /'

# --- 4. Κώδικας --------------------------------------------------------------
step "4/7  Λήψη του κώδικα στο $REPO_DIR"
mkdir -p "$WORKDIR"
if [ -d "$REPO_DIR/.git" ]; then
  note "Ο φάκελος υπάρχει ήδη και δεν μεταβάλλεται."
else
  git clone --branch "$BRANCH" "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"

# --- 5. Περιβάλλον Python ----------------------------------------------------
step "5/7  Περιβάλλον Python και βιβλιοθήκες "
if [ ! -d .venv ]; then
  uv venv --python "$PYTHON_VERSION" --seed .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [ "$HAS_GPU" = "1" ]; then JAX_SPEC="jax[cuda12]==$JAX_VERSION"; else JAX_SPEC="jax==$JAX_VERSION"; fi
# Το setuptools παρέχει το distutils, το οποίο απαιτεί το training/train.py
# και δεν περιλαμβάνεται στην Python 3.12.
uv pip install "$JAX_SPEC" -r requirements.txt setuptools

# PyTorch για CPU: χρησιμοποιείται μόνο για την εκτέλεση του δικτύου της
# πολιτικής, ώστε να μη δεσμεύεται μνήμη της κάρτας γραφικών.
if ! uv pip install torch --index-url https://download.pytorch.org/whl/cpu; then
  warn "Η έκδοση του PyTorch για CPU δεν είναι διαθέσιμη. Εγκαθίσταται η έκδοση του PyPI."
  uv pip install torch
fi

# --- 6. Αρχείο ρύθμισης EGL ---------------------------------------
step "6/7  Αρχείο ρύθμισης EGL για το training/train.py"
ICD=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
if [ -f "$ICD" ]; then
  note "Υπάρχει ήδη."
else
  # Το train.py επιχειρεί να το δημιουργήσει και αποτυγχάνει χωρίς δικαιώματα root.
  $SUDO mkdir -p "$(dirname "$ICD")"
  printf '{\n    "file_format_version" : "1.0.0",\n    "ICD" : {\n        "library_path" : "libEGL_nvidia.so.0"\n    }\n}\n' | $SUDO tee "$ICD" >/dev/null
  note "Δημιουργήθηκε το $ICD"
fi

# --- 7. Έλεγχοι --------------------------------------------------------------
step "7/7  Έλεγχοι (στην πρώτη εκτέλεση λαμβάνεται και το mujoco_menagerie)"
HAS_GPU="$HAS_GPU" python - <<'PYEOF'
import os, sys, time, warnings
warnings.filterwarnings("ignore")
ok = True
def line(name, good, detail=""):
    global ok
    ok = ok and good
    print(f"    [{'OK' if good else 'ΑΠΟΤΥΧΙΑ'}] {name}" + (f": {detail}" if detail else ""))

import jax, jax.numpy as jp, mujoco, brax, numpy as np
line("Εκδόσεις", True, f"jax {jax.__version__}, mujoco {mujoco.__version__}, brax {brax.__version__}, numpy {np.__version__}")

devs = [str(d) for d in jax.devices()]
want_gpu = os.environ.get("HAS_GPU") == "1"
has_gpu = any("cuda" in d.lower() or "gpu" in d.lower() for d in devs)
line("JAX σε κάρτα γραφικών" if want_gpu else "JAX σε CPU", has_gpu or not want_gpu, ", ".join(devs))
x = jp.ones((512, 512)); line("Υπολογισμός JAX", float((x @ x).sum()) == 512.0 ** 3)

import distutils.util  # noqa: F401  (απαιτείται από το training/train.py)
line("distutils διαθέσιμο (μέσω setuptools)", True)

t = time.time()
import robots
from robots.joystick_pgtt import Joystick
cfg = robots.get_robot_config("go2")
env = Joystick(consts=cfg, task="flat_terrain", config=cfg.default_config())
state = jax.jit(env.reset)(jax.random.PRNGKey(0))
state = jax.jit(env.step)(state, jp.zeros(env.action_size))
obs_dim = int(state.obs["state"].shape[0])
line("Περιβάλλον GO2 (reset + step)", obs_dim == 153, f"παρατήρηση {obs_dim}, {time.time() - t:.0f} s")

import torch
import deploy.policy_net as pn
net = pn.policy_net(policy_file="policies/policy_go2_pgtt_level10_run0")
act = net(torch.zeros((1, obs_dim), dtype=torch.float32)).detach().numpy().squeeze()
line("Πολιτική PGTT (PyTorch)", act.shape == (12,), f"torch {torch.__version__}")

print()
print("    Η εγκατάσταση ολοκληρώθηκε." if ok else "    Αποτυχία ελέγχου. Βλ. τα μηνύματα παραπάνω.")
sys.exit(0 if ok else 1)
PYEOF

cat <<EOF

Ενεργοποίηση του περιβάλλοντος:

    source $REPO_DIR/.venv/bin/activate
EOF
