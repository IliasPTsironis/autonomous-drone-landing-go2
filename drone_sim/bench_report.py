"""Benchmark table (step 0 and every later comparison): one column per results .json.

python bench_report.py b0_kin.json b0_cf.json --labels "v4 kinematic" "v4 + physics/firmware"
Success rate with a 95 % Wilson interval; continuous metrics as median [p10-p90].
"""
import argparse
import json
import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def med(v):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    return f"{np.median(v):.2f} [{np.percentile(v, 10):.2f}-{np.percentile(v, 90):.2f}]"


def column(R):
    valid = [r for r in R if r["result"] not in ("go2_fell", "recording_end")]
    n = len(valid)
    ok = [r for r in valid if r["result"] == "landed"]
    touched = [r for r in valid if r.get("touchdown") or r["result"] in ("landed", "missed_pad")]
    lo, hi = wilson(len(ok), n)
    out = {
        "episodes (valid)": f"{n}",
        "landed (<5 cm)": f"{len(ok)}/{n} = {100 * len(ok) / max(n, 1):.0f} % [{100 * lo:.0f}-{100 * hi:.0f}]",
    }
    for kind in ("missed_pad", "slid_off", "hit_ground", "timeout"):
        out[kind] = str(sum(r["result"] == kind for r in valid))
    if any("stayed_on_pad" in r for r in valid):
        st = [r for r in touched if r.get("stayed_on_pad")]
        out["stayed on walking GO2 (5 s)"] = f"{len(st)}/{len(touched)}"
    out["offset at touchdown [cm]"] = med([r.get("offset_cm") for r in touched])
    out["rel. horiz. speed at touchdown [m/s]"] = med([r.get("rel_speed_xy") for r in touched])
    out["rel. vert. speed at touchdown [m/s]"] = med([r.get("vz") for r in touched])
    out["search time [s]"] = med([r.get("search_s") for r in valid])
    out["first sighting -> touchdown [s]"] = med([r.get("detect_to_land_s") for r in valid])
    out["marker lost (REACQUIRE) per ep."] = med([r.get("n_lost") for r in valid])
    out["lost near pad per ep."] = med([r.get("n_commit_lost") for r in valid])
    out["IMM rel. error [cm]"] = med([r.get("pred_err_cm_mean") for r in valid])
    out["max height-estimate error [cm]"] = med([r.get("max_z_err_cm") for r in valid])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--md", default=None, help="also write a markdown table here")
    a = ap.parse_args()
    labels = a.labels or a.files
    cols = [column(json.load(open(f))) for f in a.files]
    keys = []
    for c in cols:
        keys += [k for k in c if k not in keys]
    w = max(len(k) for k in keys)
    print(f"{'':{w}s} | " + " | ".join(f"{l:>30s}" for l in labels))
    for k in keys:
        print(f"{k:{w}s} | " + " | ".join(f"{c.get(k, '-'):>30s}" for c in cols))
    if a.md:
        with open(a.md, "w") as f:
            f.write("| | " + " | ".join(labels) + " |\n|---|" + "---|" * len(labels) + "\n")
            for k in keys:
                f.write(f"| {k} | " + " | ".join(c.get(k, "-") for c in cols) + " |\n")


if __name__ == "__main__":
    main()
