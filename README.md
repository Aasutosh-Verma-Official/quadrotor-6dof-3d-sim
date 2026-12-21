# 6-DOF Quadrotor Drone: 3D Physics Simulation, Minimum-Snap Trajectories, 3D EKF and Flight Control

This project is a 3D simulation of a quadrotor drone (a drone with four rotors) flying through an aerial obstacle course. It is written in Python and uses PyBullet for rigid-body physics. The drone flies through four gates and around five vertical pillars. During the flight it is pushed by two wind gusts, and at 8.8 s it drops a 0.25 kg cargo box.

The goal of the project is to compare the main building blocks of an autonomous flight system on the same mission: path planning, trajectory generation, state estimation and feedback control. Each part is implemented from its equations, so the code can be read next to the maths.

**New to the terms?** [docs/CONCEPTS_AND_MATH.md](docs/CONCEPTS_AND_MATH.md) explains every concept, term and equation in this repository in plain English, with the maths and the file that implements it.

---

## What the project does

1. **3D physics simulation (`sim_3d.py`, `urdf_builder.py`).** The drone model is generated as a URDF file (a standard robot description format) with a body, four arms in an X layout, four rotors, landing skids and a cargo box underneath. PyBullet applies the thrust of each rotor, the drag of the air, the wind gusts and gravity, and advances the physics 240 times per second. At 8.8 s the cargo box is released and falls to the floor, so the drone suddenly becomes 0.25 kg lighter.

2. **Path planning and trajectory generation (`trajectory.py`).** A 3D RRT\* planner (a sampling-based path planner) finds a route from the start, through all four gates, to the goal. A Minimum-Snap optimiser then turns the route into a smooth curve in time. The smooth curve is checked every 0.02 s against every pillar and gate frame, and the flown trajectory uses a refined set of waypoints that keeps it clear of the obstacles.

3. **State estimation (`ekf_3d.py`).** A 9-state Extended Kalman Filter (EKF) estimates the drone's 3D position, velocity and orientation from noisy sensors: an IMU (accelerometer and gyroscope), a barometer, a magnetometer and occasional sightings of fixed beacons. It is compared with dead reckoning, which only integrates the IMU and barometer and slowly drifts away.

4. **Flight control (`controllers.py`).** Three controllers try to follow the same trajectory under the same disturbances:
   - **Cascaded PID**: a classic controller with an outer position loop and an inner attitude loop.
   - **12-state LQR**: an optimal linear controller designed around the hover condition.
   - **Geometric SE(3) control**: a nonlinear controller that works directly with rotation matrices.

---

## Demo video

`outputs/quadrotor_3d_demo.mp4` is a 1280x720, 30 fps recording of the PyBullet flight with the Geometric SE(3) controller. The side panel shows the top-down path, the EKF estimate, the wind-gust and payload-release events, and the live tracking error.

[Watch the 3D demo video](outputs/quadrotor_3d_demo.mp4)

---

## Method summary

### Dynamics and rotor allocation

The drone has 6 degrees of freedom: three for position and three for orientation. Its motion is described by the Newton-Euler equations on SE(3), the space of 3D positions and rotations:

$$
m \dot{\mathbf{v}} = -m g \mathbf{e}_3 + f R \mathbf{e}_3 - C_d \mathbf{v} + \mathbf{F}_{\text{wind}},
\qquad
J \dot{\boldsymbol{\Omega}} = -\boldsymbol{\Omega} \times (J \boldsymbol{\Omega}) + \boldsymbol{\tau} + \boldsymbol{\tau}_{\text{wind}}
$$

Each rotor produces a thrust $k_F \omega_i^2$ and a small reaction torque $k_M \omega_i^2$. A 4x4 allocation matrix converts the four squared rotor speeds into total thrust and the three body torques. Controllers compute the thrust and torques they want, and the inverse of this matrix gives the rotor speeds, limited to the motor range. The controllers then send these rotor speeds to the PyBullet model. See [6-DOF dynamics](docs/CONCEPTS_AND_MATH.md#1-6-dof-and-the-x-configuration-quadrotor) and [rotor allocation](docs/CONCEPTS_AND_MATH.md#2-rigid-body-newton-euler-dynamics-on-se3-and-rotor-allocation) in the concepts guide.

### Minimum-Snap trajectory

For each axis, every segment between two waypoints is a 7th-order polynomial. The optimiser chooses the polynomial coefficients that minimise the total squared snap (the fourth derivative of position), subject to passing through every waypoint and keeping position and its first four derivatives continuous where segments meet:

$$
\min_{\mathbf{c}} \; \mathbf{c}^T Q \mathbf{c} \quad \text{subject to} \quad A\mathbf{c} = \mathbf{b}
$$

This constrained problem is solved as one linear KKT system. Low snap means the rotor commands change smoothly, which helps the drone follow the path without sudden jerks. The planner and optimiser are explained in [3D RRT*](docs/CONCEPTS_AND_MATH.md#3-3d-rrt-path-planning) and [Minimum-Snap](docs/CONCEPTS_AND_MATH.md#4-7th-order-minimum-snap-trajectory-c4-continuity-and-the-kkt-system).

![3D RRT* route and Minimum-Snap trajectory](outputs/trajectory_min_snap.png)

### 3D Extended Kalman Filter

The EKF keeps an estimate of $[p_x, p_y, p_z, v_x, v_y, v_z, \phi, \theta, \psi]$ and its uncertainty. The IMU drives the prediction step at 240 Hz. Barometer altitude and magnetometer heading are fused at 20 Hz, and beacon range, azimuth and elevation are fused at 10 Hz when a beacon is within 6.2 m. A beacon reading is rejected if its Mahalanobis distance is above the chi-squared threshold $\chi^2_{0.99,\,3} = 11.345$. This matters because small sensor biases, if left uncorrected, add up over time and make the position estimate drift. The filter details are in [the EKF section](docs/CONCEPTS_AND_MATH.md#5-9-state-3d-extended-kalman-filter).

![3D EKF localisation compared with dead reckoning](outputs/ekf_3d_localization.png)

### Geometric SE(3) controller

The controller first computes the thrust vector it wants in the world frame from the position and velocity errors, the reference acceleration and a bounded integral term:

$$
\mathbf{F}_d = -k_x \mathbf{e}_x - k_v \mathbf{e}_v - k_I \mathbf{e}_I + m g \mathbf{e}_3 + m \mathbf{a}_r + C_d \mathbf{v}_r
$$

The direction of $\mathbf{F}_d$ sets the desired tilt, and the attitude error is measured directly between two rotation matrices:

$$
\mathbf{e}_R = \frac{1}{2}\left(R_d^T R - R^T R_d\right)^\vee, \qquad
\boldsymbol{\tau} = -k_R \mathbf{e}_R - k_\Omega \mathbf{e}_\Omega + \boldsymbol{\Omega} \times (J \boldsymbol{\Omega})
$$

Because the attitude error is defined on the rotation itself, the controller stays well behaved at large tilt angles, where an Euler-angle controller becomes less accurate. This is one reason it recovers faster after a gust. The three controllers are compared in [the controller section](docs/CONCEPTS_AND_MATH.md#6-flight-controllers-cascaded-pid-12-state-lqr-and-geometric-se3).

![Controller benchmark](outputs/controller_benchmark.png)

The full derivations are in [docs/CONCEPTS_AND_MATH.md](docs/CONCEPTS_AND_MATH.md).

---

## Benchmark results

All values below come from `scripts/run_benchmarks.py` and are stored in `outputs/benchmark_results.json`. The planning time depends on the machine and can vary slightly between runs.

### 1. Path planning and trajectory

| Metric | Value |
| :--- | ---: |
| 3D RRT\* waypoints | 10 |
| 3D RRT\* path length | 14.73 m |
| 3D RRT\* planning time | 385.4 ms |
| Minimum-Snap segments (7th order, $C^4$) | 13 |
| Mission duration | 14.90 s |
| Integrated squared snap $J_{\text{snap}}$ | 2503.85 |
| Peak speed | 2.18 m/s |
| Peak reference acceleration | 3.72 m/s² |

### 2. State estimation: 3D EKF vs. dead reckoning

| Estimator | 3D RMSE | Max 3D error | Axis RMSE (X / Y / Z) | Beacon outliers |
| :--- | ---: | ---: | ---: | ---: |
| Dead reckoning (IMU + barometer) | 13.96 m | 34.40 m | n/a | n/a |
| **9-state 3D EKF** | **0.0331 m (3.31 cm)** | **0.0725 m (7.25 cm)** | **1.82 / 1.83 / 2.07 cm** | **24 rejected / 808 accepted** |

The EKF reduces the 3D position RMSE by 99.76% compared with dead reckoning, and the outlier gate rejects 24 bad beacon readings.

### 3. Controller comparison in PyBullet (two wind gusts and payload drop)

| Controller | 3D tracking RMSE | Wind gust peak error | Payload drop peak error | Final error | Torque RMS | Collision steps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cascaded PID | 0.2015 m (20.1 cm) | 0.3965 m (39.7 cm) | 0.3351 m (33.5 cm) | 0.0701 m | 0.0484 N·m | 0 |
| 12-state discrete LQR | 0.1137 m (11.4 cm) | 0.3060 m (30.6 cm) | 0.1530 m (15.3 cm) | 0.0654 m | **0.0308 N·m** | 0 |
| **Geometric SE(3)** | **0.0706 m (7.1 cm)** | **0.2138 m (21.4 cm)** | **0.1109 m (11.1 cm)** | **0.0433 m** | 0.0500 N·m | **0** |

Geometric SE(3) has 64.9% lower 3D RMSE than Cascaded PID and 37.9% lower than 12-state LQR. It also has the smallest peak error during the wind gusts and finishes 4.3 cm from the goal. All three controllers complete the course with zero collision steps.

### 4. Obstacle clearance

The planned trajectory is sampled every 0.02 s and checked against every pillar and gate frame. On the planned path, the gap between the drone's outer radius (0.34 m) and the nearest pillar surface is at least 0.252 m. In the simulated flights the smallest gap is 0.242 m for Geometric SE(3), 0.280 m for LQR and 0.316 m for PID. These clearance values are checked by `tests/test_clearance.py`.

---

## Quickstart

### Linux / macOS

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Run the tests
pytest -v

# Recompute the benchmark JSON and the three figures
python scripts/run_benchmarks.py

# Render the 720p demo video (needs ffmpeg)
python scripts/render_demo_video.py

# Open the interactive PyBullet window
python scripts/run_interactive.py --gui --controller se3
```

### Windows (PowerShell)

```powershell
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"

pytest -v
python scripts\run_benchmarks.py
python scripts\render_demo_video.py
python scripts\run_interactive.py --gui --controller se3
```

If `uv` is not installed, a normal virtual environment with `python -m venv .venv` and `pip install -e ".[dev]"` also works.

---

## Project structure

```text
quadrotor-3d-sim/
├── LICENSE
├── pyproject.toml
├── README.md
├── docs/
│   └── CONCEPTS_AND_MATH.md   # Plain-English guide to every concept, term and equation
├── src/quadrotor_sim/
│   ├── config.py              # Drone parameters, gate and pillar layout, wind and payload schedule
│   ├── dynamics.py            # 6-DOF Newton-Euler dynamics, rotor allocation, hover linearisation
│   ├── trajectory.py          # 3D RRT* planner, Minimum-Snap solver, clearance checks
│   ├── ekf_3d.py              # 9-state 3D EKF with beacon outlier gating
│   ├── controllers.py         # Cascaded PID, 12-state LQR and Geometric SE(3) controllers
│   ├── urdf_builder.py        # Builds the drone URDF and the floor texture
│   └── sim_3d.py              # PyBullet world, payload release, collision checks, camera, EKF evaluation
├── scripts/
│   ├── run_benchmarks.py      # Writes outputs/benchmark_results.json and the three figures
│   ├── render_demo_video.py   # Writes outputs/quadrotor_3d_demo.mp4
│   └── run_interactive.py     # Interactive flight (--gui --controller se3|lqr|pid)
├── tests/
│   ├── test_dynamics.py
│   ├── test_trajectory.py
│   ├── test_ekf_3d.py
│   ├── test_controllers.py
│   └── test_clearance.py
└── outputs/
    ├── benchmark_results.json
    ├── trajectory_min_snap.png
    ├── ekf_3d_localization.png
    ├── controller_benchmark.png
    └── quadrotor_3d_demo.mp4
```

---

## Author and license

Aasutosh Verma, Lahan, Siraha, Nepal.

Released under the [MIT License](LICENSE).
