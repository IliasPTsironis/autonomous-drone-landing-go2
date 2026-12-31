# Autonomous landing of a drone on a moving platform

*[Ελληνική έκδοση](README.md)*

**Diploma thesis**<br>
Ilias Panagiotis Tsironis<br>
Supervisor: Charalampos Bechlioulis<br>
Department of Electrical and Computer Engineering, University of Patras, Greece

![Tracking of the platform and landing in simulation](media/landing.gif)

## Abstract

This thesis studies the autonomous landing of a small quadrotor (Crazyflie 2.1, 35.5 g) on the back of a quadruped robot (Unitree GO2) that walks continuously over rough terrain. The two vehicles do not communicate, and no external positioning system is used. The quadrotor detects the robot with a convolutional neural network, estimates the relative position from nested ArUco markers, predicts the motion of the platform with an interacting multiple model (IMM) filter, and compensates disturbances with an observer. The quadruped walks with a reinforcement-learning policy that keeps its back level, developed as an extension of PGTT [1]. The evaluation is carried out in MuJoCo with the actual Crazyflie flight software in the control loop. In nominal conditions 98 of 100 landings succeed within 5 cm of the centre, and 92 of 100 in wind gusts of 1.5 m/s.

**Keywords:** autonomous landing, moving platform, quadruped robot, reinforcement learning, state estimation, disturbance observer, Crazyflie, MuJoCo

> All results come from simulation. No experiments on physical hardware have been carried out.

## 1. Scope

A landing is successful when contact occurs less than 5 cm from the centre along each axis and the quadrotor stays on the platform. Four questions are examined:

1. Is landing feasible on a platform that never stops, without communication and without external positioning?
2. How robust is it to wind, low frame rate, adverse visual conditions and sensor faults?
3. How does the gait of the quadruped affect landing success?
4. To which modelling errors is the system sensitive?

## 2. Method

```mermaid
flowchart LR
  K["AI deck camera<br/>about 9 fps"] --> N["Convolutional network<br/>detection at a distance"]
  K --> A["Nested ArUco markers<br/>relative position"]
  F["Flow deck and IMU<br/>100 Hz"] --> E["Height and velocity<br/>estimation"]
  N --> I["IMM filter<br/>platform motion prediction"]
  A --> I
  I --> G["Guidance"]
  E --> G
  E --> D["Disturbance<br/>observer"] --> G
  G --> C["Crazyflie<br/>flight software"]
```

**Quadrotor.** The mission consists of take-off, free flight, search at 2.3 m, approach, tracking and final descent. Below about 15 cm the markers leave the field of view and the alignment continues on optical flow. A safety layer performs a controlled landing when a fault is detected.

**Quadruped.** The policy is trained with PPO [2]. PGTT is extended with per-leg stance targets derived from the terrain height under each foot, a reward term for a level back, an explicit cost for falling, and training with delays and height-map errors. The code is kept in a [separate repository](https://github.com/IliasPTsironis/phase_guided_terrain_traversal/tree/level-climb), derived from the PGTT code.

**Simulation.** It includes rigid-body dynamics, the crazyflie-firmware code, a motor and battery model, wind gusts, camera blur and noise, and wireless latency and losses. Details: [docs/simulation_model.md](docs/simulation_model.md) (in Greek).

## 3. Results

### 3.1 Landing success and accuracy

![Landing success and accuracy](docs/figures/landing_en.png)

**Figure 1.** (a) Landing success with and without the disturbance observer, 100 flights per point on identical scenarios. (b) Touchdown points in nominal conditions, with the platform (solid) and the success limit (dashed). Bars are 95 % confidence intervals.

| condition | without observer | with observer | p (McNemar) |
|---|---|---|---|
| nominal | 96 | 98 | 0.69 |
| wooden floor, clutter in view | 80 | 92 | 0.012 |
| same, dim light | 81 | 91 | 0.052 |
| gusts 1.0 m/s and camera 3.3 fps | 61 | 95 | < 0.001 |
| gusts 1.5 m/s | 50 | 92 | < 0.001 |
| camera 2 fps | 50 | 84 | < 0.001 |

In nominal conditions the median offset is 2.1 cm, and the median time from first detection to contact is 9.3 s. In fault-injection tests (camera, Flow deck, height sensor, radio link) the flight ended safely in 367 of 371 cases.

### 3.2 Quadruped gait

![Falls and back tilt per policy](docs/figures/gait_en.png)

**Figure 2.** (a) Falls and (b) time with back tilt above 10°, on 100 random terrains with steps up to 10 cm. Adverse conditions include control delay, height-map errors, reduced friction and pushes. `real` and `robust` are shown for two independent trainings.

In adverse conditions, on stairs and natural terrain combined, the `robust` policy falls in 7/156 and 6/156 trials, against 48/155 for PGTT. In ideal conditions no advantage in falls is established.

### 3.3 Effect of the gait and sensitivity

![Effect of the gait policy and of the levelling error](docs/figures/robustness_en.png)

**Figure 3.** (a) Landing success with identical flight software and different gait policies. (b) Effect of a constant IMU levelling error.

- In adverse gait conditions, landings increase from 16 to 95 of 100. In ideal conditions the two policies are equivalent (90 and 90).
- Removing only the tilt from the PGTT motion gives 23 of 100. The tilt is therefore not the main cause of failure. In 41 of the 100 flights the quadruped itself falls, and in the remaining failures abrupt platform motion is a probable cause.
- The system is sensitive to a levelling error of 2°. Adding an integral term mitigates the problem (17 → 76), and its inclusion in the final version is under evaluation.

Full results: [landing](results/drone/TABLES.md), [gait](results/go2/TABLES.md), [list of experiments](results/README.md). Protocol and statistics: [docs/experimental_protocol.md](docs/experimental_protocol.md).

## 4. Limitations

- There is no experimental validation on physical hardware.
- Part of the benefit of the observer comes from avoiding a delay of about 80 ms in the velocity filter of the simulation, which may differ in the actual flight software.
- Objects in the room are visible to the sensors but do not take part in contact dynamics.
- Safe landing after loss of the radio link requires an on-board application, which has been implemented only in simulation.

## 5. Repository structure

| folder | contents |
|---|---|
| [`drone_sim/`](drone_sim/) | Simulator and algorithms of the quadrotor, version 6.7 |
| [`experiments/`](experiments/) | Scripts of experiments s09–s25 |
| [`results/`](results/) | Raw data and tables |
| [`go2/`](go2/) | Trained gait policies, checkpoints, training logs |
| [`data/`](data/) | Gait recordings, input of the simulator |
| [`cad/`](cad/) | Mechanical design of the landing platform |
| [`docs/`](docs/) | Documentation (in Greek) |
| [`media/`](media/) | Presentation and video material |
| [`tools/`](tools/) | Installation, testing, generation of tables and figures |

## 6. Reproduction

Installation: [docs/installation.md](docs/installation.md). Then:

```bash
bash tools/quick_test.sh                    # two test flights
python tools/results_tables.py --write      # tables from the raw data
python tools/figures.py                     # figures 1–3
```

## 7. Citation

See [CITATION.cff](CITATION.cff):

> I. P. Tsironis, "Autonomous landing of a drone on a moving platform", Diploma thesis, Department of Electrical and Computer Engineering, University of Patras, in progress.

## References

1. A. Ntagkas, C. Kiourt, K. Chatzilygeroudis, "PGTT: Phase-Guided Terrain Traversal for Perceptive Legged Locomotion", IEEE/RSJ IROS, 2026. [arXiv:2510.18348](https://arxiv.org/abs/2510.18348), [code](https://github.com/NtagkasAlex/phase_guided_terrain_traversal)
2. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal Policy Optimization Algorithms", 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
3. H. Xu, C. Cheng, H. Sang, Z. Wang, Q. He, X. Li, B. He, "Autonomous UAV-Quadruped Docking in Complex Terrains via Active Posture Alignment and Constraint-Aware Control", 2025. [arXiv:2509.21571](https://arxiv.org/abs/2509.21571)
4. V. Brunacci, D. Plozza, A. De Angelis, M. Magno, T. Polonelli, "Fly, Track, Land: Infrastructure-less Magnetic Localization for Heterogeneous UAV-UGV Teaming", 2026. [arXiv:2603.08926](https://arxiv.org/abs/2603.08926)

References [3] and [4] are related works on landing on quadruped robots. Third-party software: [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), [crazyflie-firmware](https://github.com/bitcraze/crazyflie-firmware).
