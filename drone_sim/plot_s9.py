"""Step 9 figure + table: landing vs gusts and vs camera frame rate.
Baseline = s9_base.json if present (same code/session as the other points), else final_v5.json.
Two success measures:  precision = landed / touchdowns (did it land < 5 cm once it touched down)
                       completion = landed / episodes where the GO2 did not fall (did it land at all in time)
python plot_s9.py  ->  s9_sensitivity.png, s9_table.md"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bench_report import wilson

BASE = "s9_base.json"

def load(f):
    if not os.path.exists(f):
        return None
    R = json.load(open(f))
    cnt = lambda res: sum(r["result"] == res for r in R)
    k = cnt("landed")
    n_td = sum(r["result"] not in ("go2_fell", "recording_end") for r in R)
    n_ok = sum(r["result"] != "go2_fell" for r in R)
    d = [r["detect_to_land_s"] for r in R if r["result"] == "landed"]
    off = [r["offset_cm"] for r in R if r.get("offset_cm") is not None]
    nan2 = (np.nan, np.nan)                 # cam2fps: 0 touchdowns -> precision and times undefined
    q = lambda a, p: float(np.percentile(a, p)) if a else np.nan
    return dict(k=k, n_td=n_td, n_ok=n_ok, prec=k / n_td if n_td else np.nan, prec_ci=wilson(k, n_td) if n_td else nan2,
                comp=k / n_ok, comp_ci=wilson(k, n_ok), d50=q(d, 50), d25=q(d, 25), d75=q(d, 75), off=q(off, 50),
                lost=np.median([r["n_lost"] for r in R]), missed=cnt("missed_pad"), ground=cnt("hit_ground"),
                slid=cnt("slid_off"), end=cnt("recording_end"), fell=cnt("go2_fell"))

wind = [(0.0, "s9_wind0.0.json"), (0.3, BASE), (0.6, "s9_wind0.6.json"), (1.0, "s9_wind1.0.json"), (1.5, "s9_wind1.5.json")]
cam = [(1 / 0.11, BASE), (1 / 0.20, "s9_cam5fps.json"), (1 / 0.30, "s9_cam3fps.json"), (1 / 0.50, "s9_cam2fps.json")]
C1, C2, TXT, TXT2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "xtick.color": TXT2, "ytick.color": TXT2})
fig, ax = plt.subplots(2, 2, figsize=(11, 7.2), sharey="row")
rows = []
for col, (pts, xl, title, base_x, fmt) in enumerate([
        (wind, "τυπική απόκλιση ριπών ανέμου [m/s]", "Άνεμος", 0.3, lambda x: f"ριπές {x:.1f} m/s"),
        (cam, "ρυθμός καρέ κάμερας μέσω WiFi [fps]", "Κάμερα / WiFi", 1 / 0.11, lambda x: f"κάμερα {x:.1f} fps")]):
    P = [(x, load(f)) for x, f in pts]
    P = sorted([(x, s) for x, s in P if s is not None], key=lambda t: t[0])
    for x, s in P:
        rows.append((fmt(x).replace(".", ","), s, abs(x - base_x) < 1e-9))
    X = np.array([x for x, _ in P]); S = [s for _, s in P]
    a = ax[0, col]
    for key, c, lab, dx in [("comp", C1, "ολοκλήρωση: προσγειώθηκε < 5 cm πριν λήξει ο χρόνος", -0.012),
                            ("prec", C2, "ακρίβεια: < 5 cm, όταν ακούμπησε", 0.012)]:
        span = X.max() - X.min()
        xx = X + dx * span
        y = np.array([100 * s[key] for s in S])
        lo = np.array([100 * s[key + "_ci"][0] for s in S]); hi = np.array([100 * s[key + "_ci"][1] for s in S])
        m = ~np.isnan(y); xx, y, lo, hi = xx[m], y[m], lo[m], hi[m]
        a.plot(xx, y, color=c, lw=2, zorder=2, label=lab)
        a.errorbar(xx, y, yerr=[y - lo, hi - y], fmt="o", ms=8, color=c, ecolor=TXT2, capsize=4, lw=1.2, zorder=3)
    a.set_title(f"({'αβ'[col]}) {title}", color=TXT)
    b = ax[1, col]
    y = np.array([s["d50"] for s in S]); m = ~np.isnan(y)
    d25 = np.array([s["d25"] for s in S])[m]; d75 = np.array([s["d75"] for s in S])[m]; Xd, y = X[m], y[m]
    b.errorbar(Xd, y, yerr=[y - d25, d75 - y], fmt="o-", ms=8, color=C1,
               ecolor=TXT2, capsize=4, lw=2)
    b.set_xlabel(xl); b.set_title(f"({'γδ'[col]}) Χρόνος από τον εντοπισμό ως την επαφή", color=TXT)
    for g in (a, b):
        g.axvline(base_x, color=TXT2, ls=":", lw=1)
        g.spines[["top", "right"]].set_visible(False); g.grid(axis="y", color="#eeeeee", lw=0.8); g.set_axisbelow(True)
    a.text(base_x, 101.5, " βάση", color=TXT2, fontsize=8.5)
for g in ax[:, 1]:
    g.invert_xaxis()                     # worse conditions to the right in both columns
ax[0, 0].set_ylabel("ποσοστό [%] (95 % CI)"); ax[0, 0].set_ylim(-4, 106)
ax[1, 0].set_ylabel("διάμεσος [s] (25–75 %)"); ax[1, 0].set_ylim(bottom=0)
ax[0, 0].legend(frameon=False, fontsize=8.5, loc="lower left")
fig.suptitle("Βήμα 9 – ευαισθησία της προσγείωσης (v5, 100 επεισόδια/σημείο, καταγραφές fastf)", color=TXT, fontsize=10)
fig.tight_layout(); fig.savefig("s9_sensitivity.png", dpi=200)
for name, f in [("ριπές 1,0 m/s + κάμερα 3,3 fps", "s9_worst.json"), ("χωρίς CNN (μόνο ArUco)", "s9_nodet.json"),
                ("IMM q ×0,15", "s9_imm_q015.json")]:
    s_ = load(f)
    if s_ is not None:
        rows.append((name, s_, False))
with open("s9_table.md", "w") as fh:
    fh.write(f"Βάση: `{BASE}`\n\n| συνθήκη | ολοκλήρωση | ακρίβεια (< 5 cm όταν ακούμπησε) | missed_pad | hit_ground | slid_off | "
             "recording_end | go2_fell | διάμεσος απόστασης [cm] | εντοπισμός→επαφή [s] | απώλειες marker |\n|" + "---|" * 11 + "\n")
    for name, s, base in rows:
        fh.write(f"| {name}{' (βάση)' if base else ''} | {s['k']}/{s['n_ok']} = {100*s['comp']:.0f} % "
                 f"[{100*s['comp_ci'][0]:.0f}–{100*s['comp_ci'][1]:.0f}] | {s['k']}/{s['n_td']} = {100*s['prec']:.0f} % "
                 f"[{100*s['prec_ci'][0]:.0f}–{100*s['prec_ci'][1]:.0f}] | {s['missed']} | {s['ground']} | {s['slid']} | "
                 f"{s['end']} | {s['fell']} | {s['off']:.1f} | {s['d50']:.1f} | {s['lost']:.0f} |\n")
print(open("s9_table.md").read()); print("saved s9_sensitivity.png, s9_table.md")
