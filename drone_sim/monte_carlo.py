"""E2: many landing episodes, both estimators, in parallel on the CPU.

  python monte_carlo.py --n 50                  # 50 seeds x 2 estimators
  python monte_carlo.py --n 50 --go2-speed 0.4 --workers 8
Results go to e2_results.json and a summary table is printed.
"""
import argparse
import json
import os
from multiprocessing import Pool

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

import run_sim

_MODEL = None
_DET = None
_REC = {}


def recording_files(spec):
    """--go2-recording may be one file, a comma-separated list or a glob ('recs/fastf_n10_e*.npz').
    Episode i uses file i % N, so N recordings x k seeds cover every terrain k times."""
    import glob
    if not spec:
        return []
    if any(c in spec for c in "*?["):
        return sorted(glob.glob(spec))
    return [f for f in spec.split(",") if f]


def _job(a):
    global _MODEL, _DET, _REC
    args, seed, kind = a
    files = recording_files(args.go2_recording)
    rec = None
    if files:
        f = files[(seed - args.first_seed) % len(files)]
        if f not in _REC:
            _REC[f] = run_sim.load_recording(f)
        rec = _REC[f]
    if _DET is None and args.detector:
        _DET = run_sim.Detector(args.detector, args.det_thr)
    if args.terrain == "pyramid" and args.go2_mode == "nature":
        args.go2_mode = "route"
    _MODEL = run_sim.build_model(args.menagerie, arena=args.arena, cam_tilt_deg=args.cam_tilt,
                                 boxes=run_sim.terrain_boxes(args, seed, rec), decorate=run_sim.lab_look(args, seed))
    args = argparse.Namespace(**{**vars(args), "estimator": kind})
    res, _ = run_sim.run_episode(_MODEL, args, seed, detector=_DET, rec=rec)
    if files:
        res["go2_rec"] = os.path.basename(f)
        res["detector"] = os.path.basename(args.detector) if args.detector else None
    return res


def main():
    ap = run_sim.make_parser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--estimators", default="surface,naive")
    ap.add_argument("--out", default="e2_results.json")
    args = ap.parse_args()
    kinds = args.estimators.split(",")
    jobs = [(args, args.first_seed + i, k) for k in kinds for i in range(args.n)]
    results = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(_job, jobs):
            results.append(r)
            print(json.dumps(r), flush=True)
    json.dump(results, open(args.out, "w"), indent=1)
    for k in kinds:
        print(f"\n=== {k} (GO2 <= {args.go2_speed} m/s, {args.n} episodes) ===")
        run_sim.summarize([r for r in results if r["estimator"] == k])


if __name__ == "__main__":
    main()
