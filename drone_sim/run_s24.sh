#!/bin/bash
# s24 (overnight): 1) LEVEL BACK WITHOUT ROBUST TRAINING: go2_d99 under stress, same terrains and seeds as run_s22.sh
#                  2) WHAT IF THE SIMULATOR IS WRONG: one error at a time that the drone's software does not know about.
# Drone v6.7 frozen: no file of it is changed (mc_perturb.py puts the errors around it).
# GO2: recordings of s22, robust policy under stress. 100 flights per point, seeds 15000-15099, compared with s22_robustS_normal.
# Resumable: finished points are skipped, so it can be stopped with Ctrl+C at any time.  Usage (inside tmux): bash run_s24.sh [workers]
set -u
V67=~/thesis/drone_sim_v67; REPO=~/thesis/phase_guided_terrain_traversal; DL=${DL:-/mnt/c/Users/ilias/Downloads}
W=${1:-8}; N=${N:-100}; ENVS=${ENVS:-$(seq 21 40)}; D99=${D99:-go2_d99_nature10_run0}
[ -n "${TMUX:-}" ] || { echo "not inside tmux - stop. First run: tmux new -s s24"; exit 1; }
source "$REPO/.venv/bin/activate" || exit 1
cd "$V67" || exit 1
pgrep -f "python (monte_carlo|mc_perturb).py" >/dev/null && { echo "another measurement is running - stop"; exit 1; }
grep -q "def _dob" dyn_drone.py && grep -q "^PAD_TOP_Z = 0.092" sim_scene.py || { echo "wrong files - stop"; exit 1; }
[ -s s22_robustS_normal.json ] && [ "$(ls recs_s22/robustS_e*.npz | grep -vc tmp)" -eq "$(echo $ENVS | wc -w)" ] || { echo "results of run_s22.sh are missing - stop"; exit 1; }
unset GUARD PERTURB
R="$V67/recs_s22"
cat > mc_perturb.py <<'PYEOF'
"""monte_carlo.py with TEST-ONLY errors of the simulator that the drone's software does not know about.
No frozen file is changed: the errors are put around the v6.7 functions at start-up.

  PERTURB="camtilt=3,flow=1.15" python mc_perturb.py <arguments of monte_carlo.py>

camtilt, camroll [deg]  the camera is mounted this much off from what the software believes
focal   [factor]        the real focal length is this times the calibrated one
stamp   [s]             the capture time of every image is believed to be this much LATER than it was
lat     [s]             extra WiFi latency, with correct time stamps
flow    [factor]        the Flow deck reports this times the real optical flow
tof     [m]             constant error of the laser height
mass    [kg]            extra weight that the firmware does not know (hover thrust stays that of the nominal drone)
thrust  [factor]        weaker motors
mu      [value]         friction between the feet and the pad (normally 0.5-1.0)
"""
import bisect, os
from dataclasses import replace
import numpy as np

import camera_model, crazyflie_plant, dyn_drone, monte_carlo, run_sim, sensors, sim_scene

KEYS = {"camtilt", "camroll", "focal", "stamp", "lat", "flow", "tof", "mass", "thrust", "mu"}
E = {k: float(v) for k, v in (x.split("=") for x in os.environ.get("PERTURB", "").split(",") if x)}
assert set(E) <= KEYS, f"unknown error in PERTURB: {set(E) - KEYS}"

if "focal" in E:                                   # only the rendered camera changes, camera_matrix() stays nominal
    _bm, _nom = run_sim.build_model, sim_scene.CAM_FOVY
    def build_model(*a, **k):
        sim_scene.CAM_FOVY = float(np.degrees(2 * np.arctan(np.tan(np.radians(_nom) / 2) / E["focal"])))
        try:
            return _bm(*a, **k)
        finally:
            sim_scene.CAM_FOVY = _nom
    run_sim.build_model = build_model

if "camtilt" in E or "camroll" in E:               # the software uses a camera attitude that is off by the mounting error
    a, b = np.radians(E.get("camtilt", 0.0)), np.radians(E.get("camroll", 0.0))
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])     # camera x = right: pitch
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])     # camera y = forward: roll
    _cp = sim_scene.SceneIO.cam_pose
    def cam_pose(self):
        p, R = _cp(self)
        return p, R @ Rx @ Ry
    sim_scene.SceneIO.cam_pose = cam_pose

if "lat" in E:
    _SP = camera_model.StreamParams
    camera_model.StreamParams = lambda **k: _SP(**{"extra_latency_s": 0.015 + E["lat"], **k})

if "stamp" in E:                                   # image of time tc is combined with the drone's position at tc + stamp
    _st = run_sim.LandingMission.step
    def step(self, t, pos, yaw, meas, dt, coarse=()):
        T, P = self.__dict__.setdefault("_hist", ([], []))
        T.append(t); P.append(np.array(pos, float))
        at = lambda s: P[min(max(bisect.bisect_left(T, s - 1e-6), 0), len(T) - 1)]
        def late(tc):
            tb = min(tc + E["stamp"], t)
            return tb, at(tb) - at(tc)
        m, c = [], []
        for tc, p, s in meas:
            tb, d = late(tc); m.append((tb, (p[0] + d[0], p[1] + d[1], p[2] + d[2], p[3]), s))
        for tc, xy in coarse:
            tb, d = late(tc); c.append((tb, np.asarray(xy, float) + d[:2]))
        return _st(self, t, pos, yaw, m, dt, c)
    run_sim.LandingMission.step = step

if "flow" in E or "tof" in E:
    _ms = sensors.FlowDeck.measure
    def measure(self, *a, **k):
        o = _ms(self, *a, **k)
        if o["flow_px"] is not None:
            o["flow_px"] = o["flow_px"] * E.get("flow", 1.0)
        if o["tof"] is not None:
            o["tof"] = max(o["tof"] + E.get("tof", 0.0), 0.0)
        return o
    sensors.FlowDeck.measure = measure

if {"mass", "thrust", "mu"} & set(E):
    _rnd = dyn_drone.CFParams.randomised
    def randomised(self, rng):
        p = _rnd(self, rng)
        return replace(p, m_extra=p.m_extra + E.get("mass", 0.0), thrust_scale=p.thrust_scale * E.get("thrust", 1.0),
                       friction=E.get("mu", p.friction))
    dyn_drone.CFParams.randomised = randomised
    if "mass" in E:
        _FW = crazyflie_plant.FirmwareController
        crazyflie_plant.FirmwareController = lambda p, *a, **k: _FW(replace(p, m_extra=p.m_extra - E["mass"]), *a, **k)

if __name__ == "__main__":
    print("errors:", E or "none", flush=True)
    monte_carlo.main()
PYEOF
echo "== drone_sim_v67 ready"
BASE=(--dynamics cf --camera realistic --estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 --safety --dob 0.8)
run() { # name recordings errors [arguments]
  local name=$1 recs=$2 err=$3; shift 3
  if [ -s "s24_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    PERTURB="$err" python mc_perturb.py "${BASE[@]}" --tilt-bias 0.5 --go2-recording "$recs" --n "$N" --first-seed 15000 --workers "$W" "$@" \
      --out "s24_$name.json" > "s24_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s24_$name.log")" || { echo "   FAILED - see s24_$name.log"; return; }
  fi
  cp "s24_$name.json" "$DL/"
}
# ---------- 1. d99 under stress ----------
if [ -e "$REPO/policies/policy_$D99" ]; then
  rec1() { local f="$R/d99S_e$1"; [ -s "$f.npz" ] && return
    cd "$REPO" && JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl python deploy/record_go2.py --policy "$D99" \
      --terrain terrains/nature10.npy --terrain-env "$1" --scenario nature --time 180 --seed 1 --speed 0.4 0.4 \
      --commands level_fast --full-collision --stress --out "$f.tmp.npz" > "$f.log" 2>&1 && mv "$f.tmp.npz" "$f.npz" || echo "   recording FAILED: $f.log"; }
  export -f rec1; export R REPO D99
  echo "== recordings of $D99: started $(date +%H:%M)"
  printf '%s\n' $ENVS | xargs -P 6 -I{} bash -c 'rec1 {}'
  have=$(ls "$R"/d99S_e*.npz 2>/dev/null | grep -vc tmp); echo "   finished $(date +%H:%M): $have recordings"
  [ "$have" -eq "$(echo $ENVS | wc -w)" ] && run d99S "$R/d99S_e*.npz" "" || echo "   recordings are missing: d99S skipped"
else echo "== policy_$D99 not found: this part is skipped"; fi
# ---------- 2. errors of the simulator, most important first ----------
P="$R/robustS_e*.npz"
run all_small   "$P" "camtilt=1.5,camroll=1,focal=1.02,stamp=0.03,lat=0.03,flow=1.05,tof=0.01,mass=0.002,thrust=0.95"
run stamp50     "$P" "stamp=0.05"
run camtilt3    "$P" "camtilt=3"
run camtilt-3   "$P" "camtilt=-3"
run flow115     "$P" "flow=1.15"
run flow085     "$P" "flow=0.85"
run mass5g      "$P" "mass=0.005"
run thrust85    "$P" "thrust=0.85"
run focal105    "$P" "focal=1.05"
run focal095    "$P" "focal=0.95"
run tiltbias2   "$P" "" --tilt-bias 2
run tof2cm      "$P" "tof=0.02"
run tof-2cm     "$P" "tof=-0.02"
run stamp100    "$P" "stamp=0.10"
run lat100      "$P" "lat=0.10"
run camroll3    "$P" "camroll=3"
run mu03        "$P" "mu=0.3"
# ---------- 3. tables ----------
python - <<'P2' 2>&1 | tee s24_summary.txt
import glob, json, os, re
from collections import Counter
from math import comb
import numpy as np
def load(f): return {r["seed"]: r for r in json.load(open(f))} if os.path.exists(f) else None
ok = lambda r: r["result"] == "landed"; med = lambda d, k: np.median([r[k] for r in d.values() if ok(r) and r.get(k) is not None] or [np.nan])
def line(n, d, A):
    S = sorted(set(A) & set(d)); up = sum(ok(d[k]) and not ok(A[k]) for k in S); dn = sum(ok(A[k]) and not ok(d[k]) for k in S); m = up + dn
    p = min(1.0, 2 * sum(comb(m, k) for k in range(min(up, dn) + 1)) / 2 ** m) if m else 1.0
    c = Counter(r["result"] for r in d.values()); h = c["hit_ground"]
    print("%-11s %3d/%-4d +%d/-%-5d %-9.2g %5.1f cm %6.1f s   %s" % (n, sum(map(ok, d.values())), len(d), up, dn, p, med(d, "offset_cm"), med(d, "detect_to_land_s"),
          ", ".join("%s %d" % (k, v) for k, v in c.most_common() if k != "landed")))
A = load("s22_robustS_normal.json")
print("compared with robust under stress, no error (McNemar p, not corrected for %d comparisons)" % 17)
print("%-11s %-8s %-9s %-9s %8s %8s   %s" % ("error", "landed", "won/lost", "p", "offset", "time", "failures"))
line("none", A, A)
for n in "all_small stamp50 stamp100 lat100 camtilt3 camtilt-3 camroll3 focal105 focal095 flow115 flow085 tof2cm tof-2cm tiltbias2 mass5g thrust85 mu03".split():
    d = load("s24_%s.json" % n)
    print("%-11s missing" % n) if d is None else line(n, d, A)
D = load("s24_d99S.json")
if D:
    T = [open(f).read() for f in glob.glob("recs_s22/d99S_e*.log")]; g = lambda p: np.mean([float(re.search(p, t).group(1)) for t in T])
    print("\nlevel back WITHOUT robust training, stress (d99): GO2 falls %d/%d, mean tilt %.1f deg, %.2f m/s" % (sum("fell: YES" in t for t in T), len(T), g(r"tilt: mean ([\d.]+)"), g(r"real speed ([\d.]+)")))
    for n, d in (("pgtt", load("s22_pgttS_normal.json")), ("d99", D), ("robust", A)): line(n, d, D)
    print("(won/lost and p: against d99)")
P2
cp s24_summary.txt "$DL/"; tar czf "$DL/s24_d99_logs.tar.gz" recs_s22/d99S_e*.log 2>/dev/null
echo "== all done $(date +%H:%M)"
