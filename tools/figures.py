"""Σχήματα της αρχικής σελίδας, από τα πρωτογενή δεδομένα.

    python tools/figures.py        # γράφει docs/figures/*_el.png και *_en.png

Απαιτούνται matplotlib και τα αρχεία του φακέλου results/. Οι ράβδοι σφάλματος είναι διαστήματα εμπιστοσύνης 95 % κατά Wilson.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from results_tables import P, POLICIES, go2_row, load, wilson

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
MAIN, REF, MID, GRID = "#1B4F72", "#767676", "#B9770E", "#E3E6E8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 250, "savefig.bbox": "tight", "axes.axisbelow": True})


def rate(name):
    d = load(name); k, n = sum(r["result"] == "landed" for r in d.values()), len(d); lo, hi = wilson(k, n)
    return 100 * k / n, 100 * lo, 100 * hi


def dots(ax, y, vals, **k):
    x = [v[0] for v in vals]
    ax.errorbar(x, y, xerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], fmt=k.pop("marker", "o"), capsize=2.5, lw=1.3, ms=6, **k)


def letter(ax, s, dx=-0.02):
    ax.text(dx, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=11, ha="right", va="bottom")


def style(ax, xlabel):
    ax.set_xlim(-3, 104); ax.set_xticks(range(0, 101, 25)); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_xlabel(xlabel); ax.tick_params(axis="y", length=0)


def landing(L, lang):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1]}, layout="constrained")
    rows = [(L("κανονικές", "nominal"), "s20_{}_final"), (L("ξύλινο δάπεδο, εμπόδια\nστο οπτικό πεδίο", "wooden floor, clutter\nin view"), "s21_{}_lab"), (L("το ίδιο, χαμηλός φωτισμός", "same, dim light"), "s21_{}_labdim"),
            (L("ριπές 1,0 m/s, κάμερα 3,3 fps", "gusts 1.0 m/s, camera 3.3 fps"), "s20_{}_worst"), (L("ριπές 1,5 m/s", "gusts 1.5 m/s"), "s20_{}_wind1.5"), (L("κάμερα 2 fps", "camera 2 fps"), "s20_{}_cam2fps")]
    y = list(range(len(rows)))[::-1]
    dots(a, [v - 0.14 for v in y], [rate(f.format("base")) for _, f in rows], color=REF, mfc="white", marker="s", label=L("χωρίς παρατηρητή", "without observer"))
    dots(a, [v + 0.14 for v in y], [rate(f.format("obs")) for _, f in rows], color=MAIN, label=L("με παρατηρητή (v6.7)", "with observer (v6.7)"))
    a.set_yticks(y, [r[0] for r in rows]); a.set_ylim(-0.6, len(rows) - 0.4); style(a, L("επιτυχείς προσγειώσεις (%)", "successful landings (%)")); a.set_xlim(35, 102); a.set_xticks([40, 60, 80, 100])
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=2); letter(a, "a", -0.02)
    d = [r for r in load("s20_obs_final").values() if r.get("td_rel_xy_pad_cm")]
    ok = [r["td_rel_xy_pad_cm"] for r in d if r["result"] == "landed"]; no = [r["td_rel_xy_pad_cm"] for r in d if r["result"] != "landed"]
    b.add_patch(plt.Rectangle((-14, -14), 28, 28, fill=False, ec="#333333", lw=1)); b.add_patch(plt.Rectangle((-5, -5), 10, 10, fill=False, ec=MID, lw=1.3, ls=(0, (4, 2))))
    b.scatter(*zip(*ok), s=11, color=MAIN, alpha=0.75, lw=0)
    if no: b.scatter(*zip(*no), s=20, marker="x", color="#A93226", lw=1.3)
    b.set_aspect("equal"); b.set_xlim(-15, 15); b.set_ylim(-15, 15); b.set_xticks([-10, -5, 0, 5, 10]); b.set_yticks([-10, -5, 0, 5, 10]); b.set_xlabel(L("x βάσης (cm)", "pad x (cm)")); b.set_ylabel(L("y βάσης (cm)", "pad y (cm)")); letter(b, "b", -0.1)
    print(lang, "touchdowns", len(ok), len(no)); fig.savefig(OUT / f"landing_{lang}.png"); plt.close(fig)


def robustness(L, lang):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.5), layout="constrained")
    g = [("PGTT", "s22_pgttS_normal"), (L("d99: οριζόντια πλάτη", "d99: level back"), "s24_d99S"), (L("robust: οριζόντια πλάτη,\nανθεκτική εκπαίδευση", "robust: level back,\nrobust training"), "s22_robustS_normal")]
    y = [2, 1, 0]; dots(a, y[:2], [rate(f) for _, f in g[:2]], color=REF, mfc="white", marker="s"); dots(a, y[2:], [rate(g[2][1])], color=MAIN)
    a.set_yticks(y, [n for n, _ in g]); a.set_ylim(-0.5, 2.5); style(a, L("επιτυχείς προσγειώσεις (%)", "successful landings (%)")); a.set_title(L("Πολιτική βάδισης, δυσμενείς συνθήκες", "Gait policy, adverse conditions")); letter(a, "a")
    c = [(0, "s22_robustS_normal", "s25_obsI_att0"), (1, "s25_obs_att1", "s25_obsI_att1"), (2, "s25_obs_att2", "s25_obsI_att2")]
    for off, i, col, m, mfc, lab in ((-0.03, 1, MAIN, "o", MAIN, "v6.7"), (0.03, 2, MID, "D", "white", L("v6.7 και ολοκληρωτικός όρος", "v6.7 with integral term"))):
        v = [rate(r[i]) for r in c]; b.errorbar([r[0] + off for r in c], [x[0] for x in v], yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]], color=col, marker=m, mfc=mfc, ms=6, lw=1.3, capsize=2.5, label=lab)
    b.set_xticks([0, 1, 2]); b.set_xlim(-0.2, 2.2); b.set_ylim(-3, 104); b.set_yticks(range(0, 101, 25)); b.grid(axis="y", color=GRID, lw=0.8); b.set_xlabel(L("σφάλμα οριζοντίωσης IMU (°)", "IMU levelling error (°)")); b.set_ylabel(L("προσγειώσεις (%)", "landings (%)"))
    b.legend(loc="lower left"); b.set_title(L("Ευαισθησία στο σφάλμα οριζοντίωσης", "Sensitivity to levelling error")); letter(b, "b", -0.1); fig.savefig(OUT / f"robustness_{lang}.png"); plt.close(fig)


def gait(L, lang):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, layout="constrained")
    sel = [(L("PGTT", "PGTT"), 0), ("d99", 1), (L("real, σπόρος 0", "real, seed 0"), 2), (L("real, σπόρος 1", "real, seed 1"), 3), (L("robust, σπόρος 0", "robust, seed 0"), 4), (L("robust, σπόρος 1", "robust, seed 1"), 5)]
    y = list(range(len(sel)))[::-1]
    for test, off, col, m, mfc, lab in (("nature", 0.14, REF, "s", "white", L("ιδανικές συνθήκες", "ideal conditions")), ("nature_stress", -0.14, MAIN, "o", MAIN, L("δυσμενείς συνθήκες", "adverse conditions"))):
        rows = [go2_row(*POLICIES[i][1:], test) for _, i in sel]; v = []
        for r in rows:
            k, n = int(r["falls"]), int(r["runs"]); lo, hi = wilson(k, n); v.append((100 * k / n, 100 * lo, 100 * hi))
        dots(ax[0], [q + off for q in y], v, color=col, mfc=mfc, marker=m, label=lab); ax[1].plot([float(r["above10_%"]) for r in rows], [q + off for q in y], m, color=col, mfc=mfc, ms=6)
    ax[0].set_yticks(y, [n for n, _ in sel]); ax[0].set_ylim(-0.6, len(sel) - 0.4); ax[0].set_xlim(-2, 66); ax[0].set_xlabel(L("πτώσεις ανά 100 δοκιμές των 150 s", "falls per 100 trials of 150 s")); ax[1].set_xlim(-1, 31); ax[1].set_xlabel(L("χρόνος με κλίση πλάτης > 10° (%)", "time with back tilt > 10° (%)"))
    for k, q in enumerate(ax): q.grid(axis="x", color=GRID, lw=0.8); q.tick_params(axis="y", length=0); letter(q, "ab"[k], -0.02)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=2); fig.savefig(OUT / f"gait_{lang}.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in ("el", "en"):
        L = (lambda el, en: el) if lang == "el" else (lambda el, en: en)
        landing(L, lang); robustness(L, lang); gait(L, lang)
