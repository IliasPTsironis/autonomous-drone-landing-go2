#!/bin/bash
# s22: DOES THE LEVEL BACK HELP THE LANDING?  Same drone (v6.7, frozen), same terrains, same seeds,
# two walking policies: pgtt (Ntagkas) and robust (ours), each in ideal and in stress conditions.
#   terrains: nature10 #21-40, chosen before seeing any result, never used by the drone before.
#             No terrain is excluded: falls and stuck robots stay in the numbers.
#   flights : 100 per point, seeds 15000-15099 (5 per terrain), normal wind and gusts 1.5 m/s
# Plus the missing part of the observer ablation (old recordings, same seeds as run_s20.sh).
# Resumable: finished recordings and points are skipped.  Usage (inside tmux): bash run_s22.sh [workers]
set -u
V67=~/thesis/drone_sim_v67; REPO=~/thesis/phase_guided_terrain_traversal; DL=${DL:-/mnt/c/Users/ilias/Downloads}
W=${1:-8}; N=${N:-100}; ENVS=${ENVS:-$(seq 21 40)}
PGTT=go2_pgtt_level13_run0; ROBUST=${ROBUST:-go2_robust_nature10_run0}
[ -n "${TMUX:-}" ] || { echo "not inside tmux - stop. First run: tmux new -s s22"; exit 1; }
source "$REPO/.venv/bin/activate" || exit 1
pgrep -f "python monte_carlo.py" >/dev/null && { echo "another measurement is running - stop"; exit 1; }
for p in $PGTT $ROBUST; do [ -e "$REPO/policies/policy_$p" ] || { echo "missing policy_$p in $REPO/policies - stop"; exit 1; }; done
grep -q -- '"--stress"' "$REPO/deploy/record_go2.py" || { echo "old record_go2.py (no --stress) - stop"; exit 1; }
cd "$V67" || exit 1
grep -q "def _dob" dyn_drone.py && grep -q "def _outside" mission.py && grep -q "^PAD_TOP_Z = 0.092" sim_scene.py || { echo "wrong files - stop"; exit 1; }
unset GUARD
R="$V67/recs_s22"; mkdir -p "$R"
echo "== drone_sim_v67 ready"

# ---------- 1. GO2 recordings (CPU, 6 at a time) ----------
rec1() {  # tag policy env [extra]
  local f="$R/$1_e$3"
  [ -s "$f.npz" ] && return
  cd "$REPO" && JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl python deploy/record_go2.py --policy "$2" \
    --terrain terrains/nature10.npy --terrain-env "$3" --scenario nature --time 180 --seed 1 --speed 0.4 0.4 \
    --commands level_fast --full-collision ${4:-} --out "$f.tmp.npz" > "$f.log" 2>&1 \
    && mv "$f.tmp.npz" "$f.npz" || echo "   recording FAILED: $f.log"
}
export -f rec1; export R REPO
echo "== recordings: started $(date +%H:%M)"
for e in $ENVS; do
  echo "pgtt $PGTT $e"; echo "robust $ROBUST $e"
  echo "pgttS $PGTT $e --stress"; echo "robustS $ROBUST $e --stress"
done | xargs -P 6 -L 1 bash -c 'rec1 "$@"' _
want=$(( 4 * $(echo $ENVS | wc -w) )); have=$(ls "$R"/*_e*.npz 2>/dev/null | grep -vc tmp)
echo "   finished $(date +%H:%M): $have/$want recordings"
[ "$have" -eq "$want" ] || { echo "recordings are missing - stop (run the script again to retry)"; exit 1; }

# ---------- 2. landings ----------
BASE=(--estimators surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard --detector detector_v5lab.pt --det-thr 0.7 --safety)
OBS=(--dob 0.8 --tilt-bias 0.5)
run() { local name=$1 recs=$2; shift 2
  if [ -s "s22_$name.json" ]; then echo "== $name: already done"; else
    echo "== $name: started $(date +%H:%M)"
    python monte_carlo.py --dynamics cf --camera realistic --go2-recording "$recs" \
      --n "$N" --first-seed 15000 --workers "$W" "${BASE[@]}" "$@" --out "s22_$name.json" > "s22_$name.log" 2>&1 \
      && echo "   finished $(date +%H:%M): $(grep -m1 '^landed' "s22_$name.log")" || { echo "   FAILED - see s22_$name.log"; return; }
  fi
  cp "s22_$name.json" "$DL/"
}
for m in pgtt robust pgttS robustS; do run "${m}_normal" "$R/${m}_e*.npz" "${OBS[@]}"; done
for m in pgtt robust pgttS robustS; do run "${m}_wind1.5" "$R/${m}_e*.npz" "${OBS[@]}" --wind 1.5; done
# observer ablation: only the lag-free velocity (gain ~0), to compare with s20_base_* and s20_obs_*
run velonly_wind1.5 "recs/robust_n10_e*.npz" --dob 0.005 --tilt-bias 0.5 --wind 1.5
run velonly_worst   "recs/robust_n10_e*.npz" --dob 0.005 --tilt-bias 0.5 --wind 1.0 --cam-transfer 0.30

# ---------- 3. tables ----------
python - <<'P' 2>&1 | tee s22_summary.txt
import glob, json, os, re
from math import comb
import numpy as np
def load(f): return {r["seed"]: r for r in json.load(open(f))} if os.path.exists(f) else None
def mcnemar(up, dn):
    m = up + dn
    return min(1.0, 2 * sum(comb(m, k) for k in range(min(up, dn) + 1)) / 2 ** m) if m else 1.0
ok = lambda r: r["result"] == "landed"
print("GO2 recordings (per terrain, then averaged)")
print("%-8s %4s %6s %6s %11s %9s %7s" % ("motion", "n", "falls", "stuck*", "mean tilt", ">10deg", "speed"))
for m in ("pgtt", "robust", "pgttS", "robustS"):
    T = [open(f).read() for f in sorted(glob.glob("recs_s22/%s_e*.log" % m))]
    g = lambda p: np.array([float(re.search(p, t).group(1)) for t in T])
    print("%-8s %4d %6d %6d %7.1f deg %7.1f %% %5.2f m/s" % (m, len(T), sum("fell: YES" in t for t in T), (g(r"m/s\) (\d+) %") > 30).sum(),
          g(r"tilt: mean ([\d.]+)").mean(), g(r"above 10 deg ([\d.]+) %").mean(), g(r"real speed ([\d.]+)").mean()))
print("* stuck for more than 30 % of the time;  S = stress conditions\n")
print("%-17s %6s %6s %6s %6s %5s %6s %7s | %9s %11s %9s %9s" % ("landings", "landed", "missed", "slid", "ground", "safe", "no end", "go2fell", "touched", "offset med", "offset90", "time med"))
for w in ("normal", "wind1.5"):
    for m in ("pgtt", "robust", "pgttS", "robustS"):
        D = load("s22_%s_%s.json" % (m, w))
        if D is None: print("%s_%s missing" % (m, w)); continue
        V = list(D.values()); c = lambda *k: sum(r["result"] in k for r in V)
        L = [r for r in V if r.get("touchdown") and r.get("offset_cm") is not None]
        off = [r["offset_cm"] for r in L] or [np.nan]; t = [r["detect_to_land_s"] for r in V if ok(r) and r.get("detect_to_land_s")] or [np.nan]
        print("%-17s %6d %6d %6d %6d %5d %6d %7d | %9d %8.1f cm %6.1f cm %7.1f s" % (m + "_" + w, c("landed"), c("missed_pad"), c("slid_off"), c("hit_ground"), c("safe_landed"),
              c("timeout", "recording_end"), c("go2_fell"), len(L), np.median(off), np.percentile(off, 90), np.median(t)))
print("\npgtt -> robust, same seeds and terrains")
print("%-20s %-24s %-11s %-26s %s" % ("", "landed", "McNemar p", "terrains better/worse", "terrain-level p"))
rng = np.random.default_rng(0)
for s, tag in (("", "ideal"), ("S", "stress")):
    for w in ("normal", "wind1.5"):
        A, B = load("s22_pgtt%s_%s.json" % (s, w)), load("s22_robust%s_%s.json" % (s, w))
        if A is None or B is None: continue
        S = sorted(set(A) & set(B)); up = sum(ok(B[k]) and not ok(A[k]) for k in S); dn = sum(ok(A[k]) and not ok(B[k]) for k in S)
        env = lambda r: r["go2_rec"].split("_e")[-1]
        E = sorted({env(A[k]) for k in S}); d = np.array([sum(int(ok(B[k])) - int(ok(A[k])) for k in S if env(A[k]) == e) for e in E], float)
        # sign-flip test on terrains: the 5 flights of one terrain are not independent
        z = (rng.choice([-1, 1], (20000, len(d))) * d).sum(1); p = (1 + (abs(z) >= abs(d.sum()) - 1e-9).sum()) / 20001
        print("%-20s %3d -> %3d (+%d/-%d)%s %-11.2g %2d / %-2d of %-14d %.2g" % (tag + ", " + w, sum(map(ok, (A[k] for k in S))), sum(map(ok, (B[k] for k in S))), up, dn, " " * 5,
              mcnemar(up, dn), (d > 0).sum(), (d < 0).sum(), len(E), p))
print("\nobserver ablation, landed/100: v6.5 -> only lag-free velocity -> full observer")
for w in ("wind1.5", "worst"):
    X = [load(f % w) for f in ("s20_base_%s.json", "s22_velonly_%s.json", "s20_obs_%s.json")]
    if any(x is None for x in X): print(w, "missing"); continue
    S = sorted(set(X[0]) & set(X[1]) & set(X[2])); n = [sum(ok(x[k]) for k in S) for x in X]
    q = [mcnemar(sum(ok(b[k]) and not ok(a[k]) for k in S), sum(ok(a[k]) and not ok(b[k]) for k in S)) for a, b in zip(X, X[1:])]
    print("%-8s %d pairs: %d -> %d (p=%.2g) -> %d (p=%.2g)" % (w, len(S), n[0], n[1], q[0], n[2], q[1]))
P
cp s22_summary.txt "$DL/"; tar czf "$DL/s22_recordings_logs.tar.gz" recs_s22/*.log
echo "== all done $(date +%H:%M)"
