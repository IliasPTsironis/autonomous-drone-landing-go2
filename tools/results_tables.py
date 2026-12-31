"""Πίνακες αποτελεσμάτων, υπολογισμένοι από τα πρωτογενή δεδομένα.

    python tools/results_tables.py            # τυπώνει τους πίνακες
    python tools/results_tables.py --write    # ενημερώνει τα results/drone/TABLES.md και results/go2/TABLES.md

Απαιτείται μόνο η πρότυπη βιβλιοθήκη της Python.
Επιτυχία = result "landed": επαφή με |x|, |y| < 5 cm από το κέντρο της βάσης και παραμονή σε αυτήν.
"""
import argparse, json, math, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "drone"


def load(name):
    p = RES / name.split("_")[0] / f"{name}.json"
    if not p.exists():
        p = next(RES.glob(f"*/{name}.json"))
    return {r["seed"]: r for r in json.loads(p.read_text())}


def wilson(k, n, z=1.96):
    if not n:
        return 0, 0
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0, (c - h) / d), min(1, (c + h) / d)


def mcnemar(a, b):
    """Ακριβές δίπλευρο McNemar στα ίδια σενάρια: (κέρδισε ο b, έχασε ο b, p)."""
    s = a.keys() & b.keys()
    w = sum(b[k]["result"] == "landed" != a[k]["result"] for k in s)
    l = sum(a[k]["result"] == "landed" != b[k]["result"] for k in s)
    n, m = w + l, min(w, l)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n) if n else 1.0
    return w, l, p


def med(d, key):
    v = [r[key] for r in d.values() if r["result"] == "landed" and r.get(key) is not None]
    return f"{st.median(v):.1f}".replace(".", ",") if v else "–"


def cell(d):
    k, n = sum(r["result"] == "landed" for r in d.values()), len(d)
    lo, hi = wilson(k, n)
    return f"**{k}**/{n} [{100*lo:.0f}–{100*hi:.0f}]"


def fp(p):
    return "<0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def pairs(title, rows, la, lb):
    out = [f"### {title}", "", f"| συνθήκη | {la} | {lb} | βελτίωση/επιδείνωση | McNemar p | απόκλιση, διάμεσος (cm) | εντοπισμός→επαφή, διάμεσος (s) |", "|---|---|---|---|---|---|---|"]
    for name, a, b in rows:
        a, b = load(a), load(b)
        w, l, p = mcnemar(a, b)
        out.append(f"| {name} | {cell(a)} | {cell(b)} | +{w}/−{l} | {fp(p)} | {med(a,'offset_cm')} → {med(b,'offset_cm')} | {med(a,'detect_to_land_s')} → {med(b,'detect_to_land_s')} |")
    return out + [""]


def single(title, rows):
    out = [f"### {title}", "", "| σειρά | προσγειώσεις [95 %] | απόκλιση, διάμεσος (cm) | εντοπισμός→επαφή, διάμεσος (s) | λοιπά αποτελέσματα |", "|---|---|---|---|---|"]
    for name, f in rows:
        d = load(f)
        c = {}
        for r in d.values():
            if r["result"] != "landed":
                c[r["result"]] = c.get(r["result"], 0) + 1
        rest = ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda x: -x[1])) or "–"
        out.append(f"| {name} | {cell(d)} | {med(d,'offset_cm')} | {med(d,'detect_to_land_s')} | {rest} |")
    return out + [""]


def read_md(path):
    """Γραμμές ενός πίνακα markdown του deploy/eval_go2.py ως λεξικά."""
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in path.read_text().splitlines() if l.startswith("|")]
    return [dict(zip(rows[0], r)) for r in rows[2:]]


GO2 = ROOT / "results" / "go2"
STAIRS, STAIRS_S, STAIRS_L, NATURE, NATURE_S = "stairs", "stairs_stress", "stairs_low", "nature", "nature_stress"
P = "go2_{}_nature10_run{}".format
POLICIES = [  # όνομα, αρχείο πολιτικής, {δοκιμή: αρχείο αξιολόγησης}
    ("PGTT", "go2_pgtt_level13_run0", {STAIRS: "lab/real", STAIRS_S: "lab/realstress", NATURE: "final/real", NATURE_S: "final/realstress"}),
    ("`d99`", P("d99", 0), {STAIRS: "lab/real", STAIRS_S: "lab/realstress", NATURE: "final/real", NATURE_S: "final/realstress"}),
    ("`real`, σπόρος 0", P("real", 0), None), ("`real`, σπόρος 1", P("real", 1), None),
    ("**`robust`, σπόρος 0**", P("robust", 0), None), ("**`robust`, σπόρος 1**", P("robust", 1), "2"), ("`robust_cc`", P("robust_cc", 0), "2")]


def go2_row(policy, files, test):
    if not isinstance(files, dict):
        files = {t: f"night{files or ''}_{t.split('_')[0]}/{t}" for t in (STAIRS, STAIRS_S, STAIRS_L, NATURE, NATURE_S)}
    if test not in files:
        return None
    return next(r for r in read_md(GO2 / "evals" / (files[test] + ".md")) if r["policy"].split(" ")[0] == policy)


def go2_tables():
    heads = [(STAIRS, "σκάλες"), (STAIRS_S, "σκάλες, δυσμενείς"), (STAIRS_L, "σκάλες, υποεκτίμηση ύψους"), (NATURE, "φυσικό"), (NATURE_S, "φυσικό, δυσμενείς")]
    f = lambda x: x.replace(".", ",")
    out = ["# Πίνακες αποτελεσμάτων: βάδιση", "", "Παράγονται αυτόματα από τα αρχεία `evals/` με `python tools/results_tables.py --write`. Συνθήκες και ορισμοί: [README.md](README.md).", "",
           "### Πτώσεις / δοκιμές (σε παρένθεση, δοκιμές με ακινησία άνω του 30 % του χρόνου)", "", "| πολιτική | " + " | ".join(h for _, h in heads) + " |", "|---|" + "---|" * len(heads)]
    for name, pol, files in POLICIES:
        rs = [go2_row(pol, files, t) for t, _ in heads]
        out.append(f"| {name} | " + " | ".join(f"{r['falls']}/{r['runs']} ({r['stuck_gt30']})" if r else "–" for r in rs) + " |")
    for col, title in (("tilt_mean_deg", "Μέση κλίση κορμού (°)"), ("above10_%", "Ποσοστό χρόνου με κλίση άνω των 10° (%)"), ("speed_m_s", "Επιτευχθείσα ταχύτητα για εντολή 0,4 m/s (m/s)")):
        out += ["", f"### {title}", "", "| πολιτική | " + " | ".join(h for _, h in heads) + " |", "|---|" + "---|" * len(heads)]
        for name, pol, files in POLICIES:
            out.append(f"| {name} | " + " | ".join(f(r[col]) if r else "–" for r in (go2_row(pol, files, t) for t, _ in heads)) + " |")
    out += ["", "### Έλεγχοι αφαίρεσης σε φυσικό έδαφος (56 δοκιμές)", "", "| πολιτική | πτώσεις | μέση κλίση (°) | χρόνος > 10° (%) |", "|---|---|---|---|"]
    ab = {"pgtt": "PGTT", "fastf": "`fastf` (αφετηρία)", "safe": "`safe`: κόστος πτώσης", "ssigma": "`safe_sigma`: και χαλαρότερη ακολούθηση ταχύτητας", "snotilt": "`safe_notilt`: χωρίς ποινή κλίσης", "snooffset": "`safe_nooffset`: χωρίς στόχους ανά πόδι"}
    for r in read_md(GO2 / "evals" / "final" / "ablation.md"):
        out.append(f"| {ab[r['policy'].split('_')[1]]} | {r['falls']}/{r['runs']} | {f(r['tilt_mean_deg'])} | {f(r['above10_%'])} |")
    return out + [""]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--write", action="store_true"); a = ap.parse_args()
    t = ["# Πίνακες αποτελεσμάτων: προσγείωση", "", "Παράγονται αυτόματα από τα πρωτογενή δεδομένα με `python tools/results_tables.py --write`.", "",
         "Επιτυχία: επαφή με |x| και |y| < 5 cm από το κέντρο και παραμονή στη βάση. Σε αγκύλες δίνεται το διάστημα εμπιστοσύνης 95 % κατά Wilson. Κάθε σειρά περιλαμβάνει 100 πτήσεις. Οι συγκρίσεις είναι κατά ζεύγη στα ίδια σενάρια, με ακριβή δίπλευρο έλεγχο McNemar χωρίς διόρθωση πολλαπλών συγκρίσεων.", ""]
    t += pairs("s20 + s21: τελική v6.7, παρατηρητής διαταραχών (σπόροι 15000–15099)", [
        ("κανονικές", "s20_base_final", "s20_obs_final"), ("ξύλινο δάπεδο, εμπόδια στο οπτικό πεδίο", "s21_base_lab", "s21_obs_lab"),
        ("το ίδιο, χαμηλός φωτισμός", "s21_base_labdim", "s21_obs_labdim"), ("ριπές 1,0 m/s και 3,3 fps", "s20_base_worst", "s20_obs_worst"),
        ("ριπές 1,5 m/s", "s20_base_wind1.5", "s20_obs_wind1.5"), ("κάμερα 2 fps", "s20_base_cam2fps", "s20_obs_cam2fps")], "χωρίς παρατηρητή", "v6.7")
    fl = [("κάμερα", "s20_obs_f_camera"), ("Flow deck", "s20_obs_f_flowdeck"), ("αισθητήρας ύψους εκτός λειτουργίας", "s21_obs_f_tof"), ("παγωμένη ένδειξη ύψους", "s21_obs_f_tofstuck"), ("ραδιοζεύξη (προσγείωση επί του οχήματος)", "s21_obs_f_radio")]
    t += ["### s20 + s21: εισαγωγή βλαβών, v6.7", "", "Προσμετρώνται μόνο οι πτήσεις στις οποίες η βλάβη εκδηλώθηκε πριν από την επαφή.", "", "| βλάβη | ασφαλείς / πτήσεις με βλάβη | μέγιστη ταχύτητα επαφής (m/s) |", "|---|---|---|"]
    S = N = 0
    for n, f in fl:
        d = [r for r in load(f).values() if r.get("t_fault") is not None and (r["result"] != "landed" or (r.get("t_land") or 0) > r["t_fault"])]
        ok = sum(r["result"] in ("landed", "safe_landed", "missed_pad") for r in d)
        v = max((r.get("impact_v") or 0) for r in load(f).values())
        S += ok; N += len(d); t.append(f"| {n} | {ok}/{len(d)} | {v:.2f} |".replace(".", ","))
    t += [f"| **σύνολο** | **{S}/{N}** | |", ""]
    t += pairs("s22: PGTT έναντι robust, νέα εδάφη 21–40", [("ιδανικές, κανονικός άνεμος", "s22_pgtt_normal", "s22_robust_normal"), ("ιδανικές, ριπές 1,5", "s22_pgtt_wind1.5", "s22_robust_wind1.5"),
        ("δυσμενείς, κανονικός άνεμος", "s22_pgttS_normal", "s22_robustS_normal"), ("δυσμενείς, ριπές 1,5", "s22_pgttS_wind1.5", "s22_robustS_wind1.5")], "PGTT", "robust")
    t += single("s23: ρόλος της κλίσης της πλάτης (δυσμενείς συνθήκες βάδισης)", [("PGTT", "s22_pgttS_normal"), ("PGTT χωρίς κλίση", "s23_flat"), ("robust", "s22_robustS_normal"), ("robust + μισή κλίση PGTT", "s23_tilt05"), ("robust + όλη η κλίση PGTT", "s23_tilt10")])
    t += single("s24: πολιτική d99 και σφάλματα του προσομοιωτή (δυσμενείς συνθήκες βάδισης)", [("χωρίς σφάλμα", "s22_robustS_normal"), ("πολιτική d99", "s24_d99S")] + [(n, "s24_" + f) for n, f in [
        ("συνδυασμός μικρών σφαλμάτων", "all_small"), ("χρονοσφραγίδα +50 ms", "stamp50"), ("χρονοσφραγίδα +100 ms", "stamp100"), ("WiFi +100 ms", "lat100"), ("κάμερα +3°", "camtilt3"), ("κάμερα −3°", "camtilt-3"), ("κάμερα πλάγια 3°", "camroll3"),
        ("εστιακή ×1,05", "focal105"), ("εστιακή ×0,95", "focal095"), ("Flow ×1,15", "flow115"), ("Flow ×0,85", "flow085"), ("ToF +2 cm", "tof2cm"), ("ToF −2 cm", "tof-2cm"), ("+5 g", "mass5g"), ("κινητήρες −15 %", "thrust85"), ("τριβή 0,3", "mu03"),
        ("οριζοντίωση 2° μόνο στον παρατηρητή (μη φυσική συνθήκη, βλ. s25)", "tiltbias2")]])
    t += single("s25: σφάλμα οριζοντίωσης του IMU σε όλους τους βρόχους", [(f"{e}, {v}", f) for e, c in [("2°", "att2"), ("1°", "att1"), ("χωρίς σφάλμα", "att0"), ("ριπές 1,5", "wind")] for v, f in [
        ("v6.7", {"att0": "s22_robustS_normal", "wind": "s22_robustS_wind1.5"}.get(c, f"s25_obs_{c}")), ("αρχικός ολοκληρωτικός όρος και ταχύτητα χωρίς καθυστέρηση (velo)", f"s25_velo_{c}"), ("v6.7 με ολοκληρωτικό όρο", f"s25_obsI_{c}")] + ([("χωρίς παρατηρητή", "s25_base_att2")] if c == "att2" else [])])
    t += pairs("s18: v5 έναντι v6.5 (σπόροι 12000–12099)", [("κανονικές", "s18_old_final", "s18_final"), ("ξύλινο δάπεδο, εμπόδια στο οπτικό πεδίο", "s18_old_lab", "s18_lab"), ("το ίδιο, χαμηλός φωτισμός", "s18_old_labdim", "s18_labdim"),
        ("ριπές 1,0 και 3,3 fps", "s18_old_worst", "s18_worst"), ("ριπές 1,5", "s18_old_wind1.5", "s18_wind1.5"), ("κάμερα 2 fps", "s18_old_cam2fps", "s18_cam2fps")], "v5", "v6.5")
    g = go2_tables()
    if a.write:
        for p, x in ((RES / "TABLES.md", t), (GO2 / "TABLES.md", g)):
            p.write_text("\n".join(x).rstrip() + "\n"); print("wrote", p.relative_to(ROOT))
    else:
        print("\n".join(t + g))


if __name__ == "__main__":
    main()
