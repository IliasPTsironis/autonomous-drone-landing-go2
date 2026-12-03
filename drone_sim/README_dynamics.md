# drone_dyn: φυσική του Crazyflie με το πραγματικό firmware (βήματα 1–2), κάμερα και καθυστέρηση (βήματα 3, 7α)

Αντικαθιστά το κινηματικό `drone_model.py` του drone_sim. Το drone είναι πλέον:

- **Στερεό σώμα στη MuJoCo** (`cf_physics.py`) με 4 ρότορες, καθυστέρηση κινητήρα, βύθιση τάσης μπαταρίας, αντίσταση ρότορα, ground effect, ριπές αέρα, πόδια με τριβή. Η βάση του GO2 είναι σώμα με **επιβαλλόμενη** κίνηση, άρα η τριβή «παρασύρει» το drone όπως μια πραγματική κινούμενη πλατφόρμα.
- **Ο πραγματικός κώδικας του firmware** (`cf_firmware.py`): τα επίσημα Python bindings του crazyflie-firmware (controllerPid, powerDistribution, powerDistributionCap), με τους σωστούς ρυθμούς: κύριος βρόχος 1 kHz, στάση 500 Hz, θέση/ταχύτητα 100 Hz. Το μόνο κομμάτι που μεταφέρθηκε σε Python είναι η αντιστάθμιση μπαταρίας (motors.c), γραμμή προς γραμμή.
- **Ο υπολογιστής μιλά στο drone όπως με το cflib** (`crazyflie_plant.py`): `command()` = `send_velocity_world_setpoint`, `stop()` = `send_stop_setpoint`, με καθυστέρηση ραδιοζεύξης.

Όλες οι παράμετροι είναι στο `cf_params.py`. Η καθεμία έχει ετικέτα πηγής: [DS] datasheet, [FW] firmware, [SI] δημοσιευμένη αναγνώριση συστήματος, [EST] εκτίμηση.

## Εγκατάσταση (μία φορά, στο WSL)

```bash
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate
cd ~/thesis && unzip drone_dyn.zip && cd drone_dyn
sudo apt install build-essential python3-dev     # αν δεν υπάρχουν ήδη
./build_cffirmware.sh                            # κατεβάζει και μεταγλωττίζει το firmware (~2 λεπτά)
echo 'export PYTHONPATH=$HOME/thesis/crazyflie-firmware/build:$PYTHONPATH' >> ~/.bashrc
source ~/.bashrc
```

Το `cffirmware_sim.patch` προσθέτει στο firmware μόνο μία συνάρτηση: ορίζει το `posCtlPid.thrustBase`, το ίδιο που θα έκανες μέσω cflib για ένα βαρύτερο drone.

## Πειράματα

```bash
python mass_budget.py                         # D0: μάζα και ώση
python exp_d1_response.py                     # D1: απόκριση σε εντολές ταχύτητας, σύγκριση με το παλιό μοντέλο
python exp_d2_touchdown.py --seeds 6 --workers 8 --dv 0,0.2,0.4,0.6,0.8,1.0
python plot_d2.py d2_touchdown.json d2_touchdown.png   # D2: μένει πάνω στο GO2;
python exp_c1_blur.py                         # C1: πόσο γρήγορα επιτρέπεται να στρίβει το drone χωρίς να χαθεί το ArUco
python exp_c2_latency.py                      # C2: τι κοστίζει η καθυστέρηση WiFi και τι κερδίζουμε με χρονοσφραγίδα λήψης
```

Τα C1 και C2 δεν χρειάζονται το cffirmware.

## Αποτελέσματα (01/12/2026, προκαταρκτικά)

- **D0:** 35,5 g (8,5 g ωφέλιμο φορτίο), λόγος ώσης/βάρους 1,86 → 1,59 καθώς αδειάζει η μπαταρία, αιώρηση στο ~72 % του PWM.
- **D1:** 90 % της εντολής σε 0,44 s (το παλιό μοντέλο 0,57 s), ~10 % υπέρβαση, νεκρός χρόνος ~50 ms, κλίση έως 17° στο βήμα 0→1 m/s.
- **D2 (144 προσγειώσεις):** με σχετική οριζόντια ταχύτητα ≤ 0,45 m/s το drone έμεινε πάντα πάνω (ολίσθηση < 2 cm). Από 0,6 m/s ξεκινούν αποτυχίες. Ένα χείλος 8 mm βοηθά.
- **C1:** με έκθεση 10 ms το ArUco 15 cm ανιχνεύεται σχεδόν πάντα έως ~2 rad/s από ύψος 1,5 m. Με 20 ms το όριο πέφτει στο ~1 rad/s.
- **C2:** με ροή ~8 fps και καθυστέρηση ~130 ms, το σφάλμα θέσης του GO2 «τώρα» πέφτει από 5,7 σε 2,7 cm με χρονοσφραγίδα λήψης, και η πρόβλεψη 0,5 s από 8,6 σε 6,8 cm.

## Αρχεία

| Αρχείο | Τι κάνει |
|---|---|
| `cf_params.py` | Μάζες, γεωμετρία, μοντέλο κινητήρα/μπαταρίας, αεροδυναμική, IMU, και τι τυχαιοποιείται στο Monte Carlo |
| `cf_physics.py` | Το σώμα του drone και η βάση του GO2 στη MuJoCo, 1 ms βήμα |
| `cf_firmware.py` | Το firmware στον βρόχο: setpoints, συμβάσεις γωνιών (legacy pitch), αντιστάθμιση μπαταρίας |
| `crazyflie_plant.py` | Ο συνδυασμός τους, με διεπαφή cflib και καθυστέρηση ραδιοζεύξης |
| `go2_carrier.py` | Κίνηση της βάσης: συνθετικό βάδισμα (ευθεία/τόξο, ταλάντωση) ή καταγραφή GO2 |
| `mass_budget.py`, `exp_d1_response.py`, `exp_d2_touchdown.py`, `plot_d2.py` | Πειράματα D0–D2 |
| `camera_model.py` | Κάμερα AI deck: θόλωμα κίνησης, θόρυβος, αυτόματη έκθεση, JPEG· ροή WiFi με τυχαία καθυστέρηση, απώλειες και «κολλήματα», χρονοσφραγίδα λήψης σε κάθε καρέ |
| `delayed_fusion.py` | Σύντηξη καθυστερημένων μετρήσεων εκτός σειράς, για οποιοδήποτε φίλτρο (και για τον IMM) |
| `exp_c1_blur.py`, `exp_c2_latency.py` | Πειράματα C1 (θόλωμα και ArUco) και C2 (καθυστέρηση και ιχνηλάτης) |
| `build_cffirmware.sh`, `cffirmware_sim.patch` | Μεταγλώττιση του firmware (commit 6548322, 30/11/2026) |

## Τι μένει για την ενσωμάτωση στο drone_sim_v4

1. Το `drone_model.py` αντικαθίσταται από το `CrazyfliePlant`. Η αποστολή στέλνει `command(t, v, yaw_rate)` όπως πριν.
2. Ο εκτιμητής Flow deck (SurfaceAware) δίνει στο firmware τη θέση και την ταχύτητα (όρισμα `estimator=`), αντί για «αλήθεια + θόρυβο».
3. Το IMU (`plant.imu()`) τροφοδοτεί τον εκτιμητή αντί για το επιταχυνσιόμετρο του κινηματικού μοντέλου.
4. Η κάμερα και οι ακτίνες του Flow deck παίρνουν την πόζα (με τις κλίσεις) από το `plant.true_state()`.
5. Η βάση ακολουθεί την καταγραφή του GO2 μέσω `RecordingCarrier`.
