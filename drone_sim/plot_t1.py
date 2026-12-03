"""Thesis figure for step 7 (T1): IMM covariance calibration on the fastf GO2 recordings.
python plot_t1.py t1_imm_consistency.json t1_imm_calibration.png"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open(sys.argv[1]))
out = sys.argv[2] if len(sys.argv) > 2 else "t1_imm_calibration.png"
qs = sorted(float(k) for k in d)
H = ["0.2", "0.4", "0.6"]
C = ["#9cc3f0", "#4a90e2", "#1a4f9c"]          # ordinal horizons: one blue hue, light->dark
AFTER, BEFORE = "#f47230", "#999999"
TXT, TXT2 = "#191919", "#666666"
Q0, Q1 = 1.0, 0.15
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "xtick.color": TXT2, "ytick.color": TXT2})
fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
g = lambda q, h, k: d[str(q) if str(q) in d else repr(q)][h][k]
hz = [float(h) for h in H]
# (a) predicted sigma vs actual error
ax[0].plot(hz, [g(Q0, h, "rms_err_cm") for h in H], color=TXT, lw=2, marker="o", ms=8, label="πραγματικό σφάλμα (RMS)")
ax[0].plot(hz, [g(Q0, h, "mean_sigma_cm") for h in H], color=BEFORE, lw=2, ls="--", marker="o", ms=8, label="προβλεπόμενο σ, q ×1 (πριν)")
ax[0].plot(hz, [g(Q1, h, "mean_sigma_cm") for h in H], color=AFTER, lw=2, marker="o", ms=8, label="προβλεπόμενο σ, q ×0,15 (μετά)")
ax[0].set_xlabel("ορίζοντας πρόβλεψης [s]"); ax[0].set_ylabel("cm"); ax[0].set_xticks(hz); ax[0].set_xticklabels(["0,2", "0,4", "0,6"])
ax[0].set_title("(α) Αβεβαιότητα που δηλώνει το IMM", color=TXT); ax[0].legend(frameon=False, fontsize=8.5)
# (b) mean NEES vs q
for h, c in zip(H, C):
    ax[1].plot(qs, [g(q, h, "mean_nees") for q in qs], color=c, lw=2, marker="o", ms=8, label=h.replace(".", ",") + " s")
ax[1].axhline(2, color=TXT2, ls="--", lw=1); ax[1].text(0.032, 2.08, "ιδανικό = 2", color=TXT2, fontsize=9)
ax[1].set_xscale("log"); ax[1].set_xlabel("συντελεστής θορύβου διεργασίας q"); ax[1].set_ylabel("μέσο NEES")
ax[1].set_title("(β) Συνέπεια (μέσος όρος)", color=TXT); ax[1].legend(frameon=False, fontsize=8.5, title="ορίζοντας", title_fontsize=8.5)
# (c) coverage
for h, c in zip(H, C):
    ax[2].plot(qs, [100 * g(q, h, "frac_inside_2sigma") for q in qs], color=c, lw=2, marker="o", ms=8, label=h.replace(".", ",") + " s")
ax[2].axhline(95, color=TXT2, ls="--", lw=1); ax[2].text(0.032, 95.4, "ιδανικό = 95 %", color=TXT2, fontsize=9)
ax[2].set_xscale("log"); ax[2].set_xlabel("συντελεστής θορύβου διεργασίας q"); ax[2].set_ylabel("% μέσα στο 2σ")
ax[2].set_title("(γ) Συνέπεια (ουρές)", color=TXT); ax[2].legend(frameon=False, fontsize=8.5, title="ορίζοντας", title_fontsize=8.5)
for a in ax[1:]:
    a.axvline(Q1, color=AFTER, lw=1.5, alpha=0.7)
    a.set_xticks([0.03, 0.1, 0.15, 0.3, 1]); a.set_xticklabels(["0,03", "0,1", "0,15", "0,3", "1"])
for a in ax:
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#eeeeee", lw=0.8); a.set_axisbelow(True)
fig.suptitle("T1 – Βαθμονόμηση IMM σε πραγματική κίνηση GO2 (10 καταγραφές fastf, 0,4 m/s)", color=TXT, fontsize=10)
fig.tight_layout(); fig.savefig(out, dpi=200); print("saved", out)
