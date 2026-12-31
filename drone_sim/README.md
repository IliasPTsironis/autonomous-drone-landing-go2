# Προσομοιωτής και αλγόριθμοι τετρακόπτερου

Έκδοση 6.7 (28/12/2026). Από αυτόν τον κώδικα προέρχονται όλες οι τελικές μετρήσεις. Το μοντέλο και οι παραδοχές περιγράφονται στο [docs/simulation_model.md](../docs/simulation_model.md).

## Εκτέλεση

Μία πτήση, με εξαγωγή βίντεο:

```bash
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate
cd ~/thesis/autonomous-drone-landing-go2/drone_sim
python run_sim.py --seed 15006 --dynamics cf --camera realistic \
  --go2-recording ../data/recordings/robust_n10/robust_n10_e15.npz \
  --estimator surface2 --lost-timeout 1.6 --pos-lead 0 --ghost-guard \
  --detector detector_v5lab.pt --det-thr 0.7 --safety --dob 0.8 --tilt-bias 0.5 --video flight.mp4
```

Οι προεπιλεγμένες τιμές του `run_sim.py` αντιστοιχούν σε παλαιότερες εκδόσεις. Η έκδοση 6.7 ορίζεται από τις παραπάνω επιλογές.

Σειρά πτήσεων: `monte_carlo.py` με τις ίδιες επιλογές (`--estimators` αντί για `--estimator`), και `--n 100 --first-seed 15000 --workers 8`.

## Οργάνωση του κώδικα

| αρχείο | λειτουργία |
|---|---|
| `run_sim.py`, `monte_carlo.py` | Εκτέλεση μίας ή πολλών πτήσεων |
| `mission.py` | Φάσεις αποστολής, καθοδήγηση, απόρριψη εσφαλμένων ανιχνεύσεων |
| `estimator.py` | Εκτίμηση ύψους και ταχύτητας |
| `tracker.py` | Φίλτρο IMM για την κίνηση της βάσης |
| `dyn_drone.py` | Σύζευξη με τη δυναμική, παρατηρητής διαταραχών |
| `safety.py` | Στρώμα ασφάλειας, εισαγωγή βλαβών |
| `vision.py`, `camera_model.py` | Ανίχνευση ArUco, μοντέλο κάμερας και ασύρματης μετάδοσης |
| `train_detector.py`, `gen_dataset*.py`, `test_cnn_lab.py` | Εκπαίδευση και αξιολόγηση του ανιχνευτή |
| `cf_physics.py`, `cf_firmware.py`, `cf_params.py`, `crazyflie_plant.py` | Δυναμική του οχήματος και λογισμικό πτήσης |
| `sim_scene.py`, `lab_scene.py`, `go2_replay.py`, `go2_carrier.py` | Σκηνή και κίνηση του τετράποδου |
| `mc_perturb.py` | Σφάλματα μοντελοποίησης (πειράματα s24, s25) |
| `detector_v5lab.pt` | Τελικός ανιχνευτής. Τα υπόλοιπα `detector*` αφορούν προηγούμενες εκδόσεις |

Οι εκδόσεις είναι διαθέσιμες ως ετικέτες git (`drone-v2` έως `drone-v6.7-final`) και περιγράφονται στο [CHANGELOG.md](../CHANGELOG.md).
