"""Compare two monte_carlo JSON results with the same seeds: python compare_runs.py A.json B.json"""
import json, sys
import numpy as np
A, B = (json.load(open(f)) for f in sys.argv[1:3])
na, nb = sys.argv[1], sys.argv[2]
a, b = {r["seed"]: r for r in A}, {r["seed"]: r for r in B}
def summ(R, name):
    land = [r for r in R if r["result"] == "landed"]
    td = [r for r in R if r["result"] not in ("go2_fell", "recording_end")]
    d = [r["detect_to_land_s"] for r in land]
    res = {}
    for r in R: res[r["result"]] = res.get(r["result"], 0) + 1
    print(f"{name}: landed {len(land)}/{len(R)}, ακρίβεια {len(land)}/{len(td)} = {100*len(land)/max(len(td),1):.0f} %")
    print(f"   εντοπισμός→επαφή: διάμεσος {np.median(d):.1f} s, p75 {np.percentile(d,75):.1f} s")
    print(f"   απόκλιση: διάμεσος {np.median([r['offset_cm'] for r in land]):.1f} cm · n_lost διάμεσος {np.median([r['n_lost'] for r in R]):.0f}")
    print(f"   σφάλμα ύψους: διάμεσος {np.median([r['max_z_err_cm'] for r in R]):.1f} cm, > 50 cm σε {sum(r['max_z_err_cm'] > 50 for r in R)} επεισόδια")
    print(f"   αποτελέσματα: {res}")
summ(A, na); summ(B, nb)
both = [s for s in a if s in b and a[s]["result"] == "landed" and b[s]["result"] == "landed"]
diff = np.array([b[s]["detect_to_land_s"] - a[s]["detect_to_land_s"] for s in both])
print(f"\nίδια seeds, προσγειώθηκαν και στα δύο: {len(both)} · χρόνος B − A: διάμεσος {np.median(diff):+.1f} s, "
      f"πιο γρήγορο το B σε {np.sum(diff < 0)}/{len(both)}")
try:
    from scipy.stats import wilcoxon
    print(f"Wilcoxon (ζεύγη) p = {wilcoxon(diff).pvalue:.2g}")
except Exception:
    pass
worse = [s for s in a if s in b and a[s]["result"] == "landed" and b[s]["result"] != "landed"]
better = [s for s in a if s in b and a[s]["result"] != "landed" and b[s]["result"] == "landed"]
print(f"χάλασαν στο B: {[(s, b[s]['result']) for s in worse]}")
print(f"διορθώθηκαν στο B: {[(s, a[s]['result']) for s in better]}")
print("μεγάλο σφάλμα ύψους στο B:", [(r['seed'], r['result'], r['max_z_err_cm']) for r in B if r['max_z_err_cm'] > 50])
