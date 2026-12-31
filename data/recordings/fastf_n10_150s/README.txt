Καταγραφές της πολιτικής go2_fastf_nature10_run0 (1/12/2026)
Έδαφος nature10.npy (σπόρος 0), περιβάλλοντα 0–19, διάρκεια 150 s, σπόρος 1, εντολή 0,4 m/s, όριο στροφής 0,7 rad/s, πλήρες μοντέλο συγκρούσεων.

Παραγωγή:
  python deploy/record_go2.py --policy go2_fastf_nature10_run0 --terrain terrains/nature10.npy
    --terrain-env K --scenario nature --time 150 --seed 1 --speed 0.4 0.4 --commands level_fast
    --full-collision --out fastf_n10_eK.npz

Πτώσεις: περιβάλλοντα 11 (104 s), 14 (83 s), 16 (125 s), 19 (131 s).
Ακινησία άνω του 30 % του χρόνου: 5 (87 %), 9 (33 %), 15 (45 %).
Μέσες τιμές: κλίση 2,2°, χρόνος με κλίση άνω των 10° 1,1 %, ταχύτητα 0,31 m/s.
