# Πολιτικές βάδισης του Unitree GO2

Ο κώδικας εκπαίδευσης, αξιολόγησης και εκτέλεσης στο φυσικό ρομπότ βρίσκεται στο [αποθετήριο βάδισης](https://github.com/IliasPTsironis/phase_guided_terrain_traversal/tree/level-climb), κλάδος `level-climb`, ως παράγωγο του κώδικα της [PGTT](https://github.com/NtagkasAlex/phase_guided_terrain_traversal).

| φάκελος | περιεχόμενο |
|---|---|
| [`policies/`](policies/) | Εκπαιδευμένες πολιτικές. Τελική: `policy_go2_robust_nature10_run0` |
| [`training_logs/`](training_logs/) | Αρχεία εκπαίδευσης |
| [`checkpoints/`](checkpoints/) | Τελευταίο σημείο ελέγχου των βασικών πολιτικών |

## Ακολουθία εκπαίδευσης

```mermaid
flowchart LR
  P[PGTT] --> L[level] --> C[climb] --> F[fastf] --> S[safe_sigma] --> D[d99] --> R[real] --> B[robust]
```

| πολιτική | `--method` | commit | μεταβολή |
|---|---|---|---|
| `level` | `level` | `118a502`, `f5238b8` | Στόχοι στήριξης ανά πόδι, ανταμοιβή οριζόντιας πλάτης |
| `climb` | `level_climb` | `a45198a` | Κατάργηση ανταμοιβής ακινησίας, ποινή κλίσης άνω των 10° |
| `fastf` | `level_fast` | `be5d88d`, `2f8a493` | Διευρυμένο εύρος εντολών ταχύτητας |
| `safe_sigma` (`ssigma`) | `level_safe_sigma` | `0eb109a`, `58ab65e` | Κόστος πτώσης, χαλαρότερη ακολούθηση ταχύτητας |
| `d99` | `level_safe_sigma` | `b4c4dfb` | Συντελεστής προεξόφλησης 0,99 |
| `real` | `level_real` | `dfb5f76` | Καθυστέρηση, σφάλματα χάρτη ύψους, ωθήσεις |
| `robust` | `level_robust` | `f02fd13` | Ευρύτερη τυχαιοποίηση, κλίμακα ύψους ×0,7–1,3, ακριβής χάρτης στο 20 % των περιβαλλόντων |

Οι πολιτικές `full*`, `freeze`, `band`, `margin` και `robust_cc` αφορούν εναλλακτικές που δεν υιοθετήθηκαν. Οι `full2` και `full3` εκπαιδεύτηκαν με εσφαλμένο μοντέλο επαφών και δεν είναι συγκρίσιμες.

## Χρήση

Οι πολιτικές αντιγράφονται στον φάκελο `policies/` του αποθετηρίου βάδισης. Από εκεί:

```bash
# βάδιση σε φυσικό έδαφος, δυσμενείς συνθήκες
python deploy/record_go2.py --policy go2_robust_nature10_run0 --terrain terrains/nature10.npy --terrain-env 3 \
  --scenario nature --time 60 --seed 1 --speed 0.4 0.4 --commands level_fast --full-collision --stress \
  --video gait.mp4 --out gait.npz

# έλεγχος του στρώματος ασφάλειας χωρίς ρομπότ (37 δοκιμές)
python -m deploy.test_safety

# τελική εκπαίδευση, περίπου 3 ώρες σε RTX 5070
METHOD=level_robust TASK=stairs PREFIX=go2_robust FROM=go2_real_nature10_run0 \
  LEVELS="level10 nature10" EXTRA="--discount 0.99" bash experiments/finetune.sh
```

Το `experiments/finetune.sh` αντικαθιστά υπάρχον σημείο ελέγχου με το ίδιο όνομα. Για νέα εκπαίδευση ορίζεται `RUN` ή `PREFIX`.
