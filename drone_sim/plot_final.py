"""Thesis figure: v4 vs v5 final-approach guidance (100 episodes each, physics + firmware +
realistic camera, fastf recordings). python plot_final.py final_v4.json final_v5.json final_landing.png"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bench_report import wilson

files = sys.argv[1:3]
out = sys.argv[3] if len(sys.argv) > 3 else "final_landing.png"
labels = ["v4 (παλιά καθοδήγηση)", "v5 (ευθυγράμμιση στα 14 cm)"]
colors = ["#257de0", "#f47230"]          # categorical slots 1-2 (validated palette)
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2})
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
for i, (f, lab, c) in enumerate(zip(files, labels, colors)):
    R = [r for r in json.load(open(f)) if r["result"] not in ("go2_fell", "recording_end")]
    k, n = sum(r["result"] == "landed" for r in R), len(R)
    lo, hi = wilson(k, n)
    p = k / n
    ax[0].bar(i, 100 * p, width=0.55, color=c, edgecolor="white", linewidth=2)
    ax[0].errorbar(i, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color=TXT2, capsize=6, lw=1.2)
    ax[0].text(i, 100 * hi + 1.5, f"{k}/{n} = {100 * p:.0f} %", ha="center", color=TXT)
    off = np.sort([r["offset_cm"] for r in R if r.get("offset_cm") is not None])
    ax[1].step(off, np.arange(1, len(off) + 1) / len(off), where="post", color=c, lw=2, label=lab)
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["v4", "v5"])
ax[0].set_ylim(60, 105); ax[0].set_ylabel("προσγειώσεις < 5 cm [%] (95 % CI)")
ax[0].set_title("Επιτυχία", color=TXT)
ax[1].axvline(5, color=TXT2, ls="--", lw=1); ax[1].text(5.1, 0.05, "5 cm", color=TXT2, fontsize=9)
ax[1].legend(loc="lower right", frameon=False, fontsize=9)
ax[1].text(0.0, -0.27, "Επιτυχία = |x| και |y| < 5 cm (τετράγωνο 10×10 cm)· η καμπύλη δείχνει την ευκλείδεια απόσταση.",
           transform=ax[1].transAxes, color=TXT2, fontsize=8)
ax[1].set_xlabel("απόσταση από το κέντρο της βάσης στην επαφή [cm]")
ax[1].set_ylabel("αθροιστικό ποσοστό επεισοδίων")
ax[1].set_title("Κατανομή απόστασης", color=TXT)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#eeeeee", lw=0.8); a.set_axisbelow(True)
fig.suptitle("Τελική κάθοδος: v4 έναντι v5 (100 επεισόδια/στήλη, φυσική + firmware + ρεαλιστική κάμερα, καταγραφές fastf)",
             color=TXT, fontsize=10)
fig.tight_layout()
fig.savefig(out, dpi=200)
print("saved", out)
