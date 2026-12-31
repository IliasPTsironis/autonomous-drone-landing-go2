# Εγκατάσταση

Απαιτείται Ubuntu, εγγενώς ή μέσω WSL2. Ως ριζικός φάκελος χρησιμοποιείται ο `~/thesis`. Η εκπαίδευση των πολιτικών βάδισης απαιτεί κάρτα γραφικών NVIDIA (πραγματοποιήθηκε σε RTX 5070, 12 GB). Ο προσομοιωτής του τετρακόπτερου εκτελείται και χωρίς κάρτα γραφικών.

## 1. Λήψη του κώδικα και περιβάλλον Python

```bash
mkdir -p ~/thesis && cd ~/thesis
git clone https://github.com/IliasPTsironis/autonomous-drone-landing-go2.git
bash autonomous-drone-landing-go2/tools/setup_environment.sh
source ~/thesis/phase_guided_terrain_traversal/.venv/bin/activate
uv pip install -r ~/thesis/autonomous-drone-landing-go2/drone_sim/requirements.txt
```

Το `setup_environment.sh` λαμβάνει το αποθετήριο της πολιτικής βάδισης (κλάδος `level-climb`) και δημιουργεί περιβάλλον με Python 3.12, JAX 0.8.0 και PyTorch.

## 2. Μοντέλα MuJoCo Menagerie

```bash
cd ~/thesis
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie && git sparse-checkout set unitree_go2 bitcraze_crazyflie_2
```

## 3. Λογισμικό πτήσης του Crazyflie

```bash
sudo apt install -y build-essential git python3-dev
cd ~/thesis/autonomous-drone-landing-go2/drone_sim && ./build_cffirmware.sh
echo 'export PYTHONPATH=$HOME/thesis/crazyflie-firmware/build:$PYTHONPATH' >> ~/.bashrc && source ~/.bashrc
```

Χρησιμοποιείται συγκεκριμένη έκδοση (commit `6548322`), ώστε τα αποτελέσματα να είναι αναπαραγώγιμα.

## 4. Έλεγχος

```bash
cd ~/thesis/autonomous-drone-landing-go2 && bash tools/quick_test.sh
```

Αναμενόμενο αποτέλεσμα: `landed 2/2`. Τα βήματα 2 έως 4 ελέγχθηκαν σε καθαρό περιβάλλον Linux χωρίς κάρτα γραφικών (Python 3.13, MuJoCo 3.3.7).

## Αντιμετώπιση προβλημάτων

| σύμπτωμα | αντιμετώπιση |
|---|---|
| `No module named cffirmware` | Δεν έχει οριστεί το `PYTHONPATH` του βήματος 3 |
| Αναμονή χωρίς μήνυμα κατά την απεικόνιση στο WSL | `sudo apt install libosmesa6` και εκτέλεση με `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` |
| `pip: command not found` | Το περιβάλλον έχει δημιουργηθεί με `uv`: `uv pip install …` |
