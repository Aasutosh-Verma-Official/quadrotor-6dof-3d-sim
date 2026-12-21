# Concepts and Maths Guide

This guide explains the ideas behind the 6-DOF quadrotor simulation. For each topic it covers four things: what the term means in plain English, why the project uses it, the maths behind it, and the file or function that implements it. You can read it from top to bottom, or jump to the section you need. The [Quick Glossary](#9-quick-glossary) at the end gives a one-sentence meaning for every acronym.

Back to the [README](../README.md).

## Contents

1. [6-DOF and the X-configuration quadrotor](#1-6-dof-and-the-x-configuration-quadrotor)
2. [Rigid-body Newton-Euler dynamics on SE(3) and rotor allocation](#2-rigid-body-newton-euler-dynamics-on-se3-and-rotor-allocation)
3. [3D RRT* path planning](#3-3d-rrt-path-planning)
4. [7th-order Minimum-Snap trajectory, C^4 continuity and the KKT system](#4-7th-order-minimum-snap-trajectory-c4-continuity-and-the-kkt-system)
5. [9-state 3D Extended Kalman Filter](#5-9-state-3d-extended-kalman-filter)
6. [Flight controllers: Cascaded PID, 12-state LQR and Geometric SE(3)](#6-flight-controllers-cascaded-pid-12-state-lqr-and-geometric-se3)
7. [PyBullet simulation, collision checking and clearance margins](#7-pybullet-simulation-collision-checking-and-clearance-margins)
8. [60-Second Project Walkthrough (STAR)](#8-60-second-project-walkthrough-star)
9. [Quick Glossary](#9-quick-glossary)

---

## 1. 6-DOF and the X-configuration quadrotor

**What it means.** Degrees of freedom (DOF) are the independent ways an object can move. A quadrotor can move along three axes (forward/back, left/right, up/down) and rotate about three axes (roll, pitch, yaw). That makes 6 degrees of freedom, written 6-DOF.

**Why it matters here.** A quadrotor has only four motors, but it must control six motions. It does this indirectly: to move sideways it tilts, so part of its thrust pushes it sideways. This is why position control and attitude control are linked, and why the controllers in this project have an outer position part and an inner attitude part.

**The X-configuration.** The four arms form an X when seen from above, so each rotor sits at 45 degrees to the forward axis. With arm length $L = 0.22$ m, the distance from the centre to each rotor, measured along the body x or y axis, is

$$
d = \frac{L}{\sqrt{2}} \approx 0.156\ \text{m}.
$$

This distance $d$ is the lever arm that turns rotor thrust differences into roll and pitch torques.

**Key parameters** (from `QuadrotorParams`):

| Parameter | Symbol | Value |
| :--- | :--- | ---: |
| Body mass | | 1.25 kg |
| Cargo payload mass | | 0.25 kg |
| Total mass at take-off | $m$ | 1.50 kg |
| Arm length | $L$ | 0.22 m |
| Inertia about body x and y | $J_{xx}, J_{yy}$ | 0.0145 kg·m² |
| Inertia about body z | $J_{zz}$ | 0.0265 kg·m² |
| Thrust coefficient | $k_F$ | $1.20\times10^{-5}$ N/(rad/s)² |
| Yaw drag-torque coefficient | $k_M$ | $2.40\times10^{-7}$ N·m/(rad/s)² |
| Rotor speed limits | $\omega_{\min}, \omega_{\max}$ | 100 to 950 rad/s |
| Outer clearance radius | | 0.34 m |

**Where it is implemented.** `src/quadrotor_sim/config.py` stores these values in `QuadrotorParams`, the course layout in `CourseConfig`, and the wind and payload schedule in `DisturbanceConfig`. `src/quadrotor_sim/urdf_builder.py` uses them in `write_quadrotor_urdf()` to generate the 3D model that PyBullet loads.

The next section explains how these motors move the drone.

---

## 2. Rigid-body Newton-Euler dynamics on SE(3) and rotor allocation

### 2.1 Frames, rotation matrices, SO(3) and SE(3)

**What it means.** The world frame is fixed to the ground. The body frame is fixed to the drone and moves with it. A rotation matrix $R$ converts a vector from the body frame to the world frame.

**SO(3)** is the set of all 3D rotation matrices. A matrix $R$ is in SO(3) if $R^T R = I$ and $\det R = 1$. **SE(3)** is the set of all 3D poses, meaning a position plus a rotation. Writing the dynamics "on SE(3)" means the orientation is stored as a rotation matrix instead of roll, pitch and yaw angles. This avoids the singularities of Euler angles, where two angles describe the same rotation.

Two small operators appear often:

- The **hat map** $\hat{\cdot}$ turns a vector into a skew-symmetric matrix, so that $\hat{\mathbf{a}}\mathbf{b} = \mathbf{a}\times\mathbf{b}$.
- The **vee map** $(\cdot)^\vee$ is the reverse operation.

They are implemented as `hat()` and `vee()` in `dynamics.py`. The same file has `euler_to_rotmat()`, `rotmat_to_euler()`, `quat_xyzw_to_rotmat()` and `wrap_angle()`, which keeps an angle between $-\pi$ and $\pi$.

### 2.2 Newton-Euler equations

**What it means.** Newton's law describes how forces change the linear motion, and Euler's equation describes how torques change the rotation.

Let $\mathbf{p}$ and $\mathbf{v}$ be the world-frame position and velocity, $R$ the body-to-world rotation, and $\boldsymbol{\Omega}$ the angular velocity in the body frame. With total thrust $f$ and body torque $\boldsymbol{\tau}$:

$$
m\dot{\mathbf{v}} = -mg\,\mathbf{e}_3 + f R\mathbf{e}_3 - C_d\mathbf{v} + \mathbf{F}_{\text{wind}}
$$

$$
\dot{R} = R\hat{\boldsymbol{\Omega}}, \qquad
J\dot{\boldsymbol{\Omega}} = -\boldsymbol{\Omega}\times(J\boldsymbol{\Omega}) + \boldsymbol{\tau} + \boldsymbol{\tau}_{\text{wind}}
$$

In plain words:

- $-mg\,\mathbf{e}_3$ is gravity, pulling down.
- $f R\mathbf{e}_3$ is the thrust, which points along the drone's own vertical axis. When the drone tilts, this vector tilts too, and that is how it moves sideways.
- $-C_d\mathbf{v}$ is linear air drag, which opposes velocity.
- $\mathbf{F}_{\text{wind}}$ and $\boldsymbol{\tau}_{\text{wind}}$ are the wind gust force and torque.
- $\boldsymbol{\Omega}\times(J\boldsymbol{\Omega})$ is the gyroscopic term, which appears when the drone rotates about more than one axis.

**Where it is implemented.** `QuadrotorDynamics.state_derivatives()` in `dynamics.py` writes these equations. In the benchmarks, the actual motion comes from PyBullet, which applies each rotor's thrust at its own position (`QuadrotorPyBulletSim.step_physics()` in `sim_3d.py`). The equations above are used to design the controllers and the LQR model.

### 2.3 Rotor thrust, torque and allocation

**What it means.** Each rotor spins at speed $\omega_i$ and pushes up with force $f_i = k_F\omega_i^2$. The spinning rotor also creates a small reaction torque about the vertical axis, $k_M\omega_i^2$. Two rotors spin clockwise and two spin counter-clockwise, so the reaction torques cancel when all four speeds are equal.

**Allocation** means working out how fast each rotor must spin to produce a wanted total thrust and torque. The allocation matrix $M$ links them:

$$
\begin{bmatrix} f \\ \tau_x \\ \tau_y \\ \tau_z \end{bmatrix}
=
\begin{bmatrix}
k_F & k_F & k_F & k_F \\
d\,k_F & -d\,k_F & -d\,k_F & d\,k_F \\
-d\,k_F & -d\,k_F & d\,k_F & d\,k_F \\
-k_M & k_M & -k_M & k_M
\end{bmatrix}
\begin{bmatrix} \omega_1^2 \\ \omega_2^2 \\ \omega_3^2 \\ \omega_4^2 \end{bmatrix}
$$

The controller outputs $[f, \tau_x, \tau_y, \tau_z]$. The code solves for the squared rotor speeds with $M^{-1}$, clips them to the motor limits, and takes the square root. Because $M$ is invertible, every reachable thrust and torque command has exactly one rotor solution.

**Where it is implemented.** `QuadrotorDynamics._build_allocation_matrix()`, `wrench_to_rotor_speeds()` (command to rotor speeds) and `rotor_speeds_to_wrench()` (rotor speeds back to thrust and torque) in `dynamics.py`. `tests/test_dynamics.py` checks that the round trip is consistent and that saturation respects the motor limits.

Once the drone can move, the next question is where it should fly. That is the job of the planner.

---

## 3. 3D RRT* path planning

**What it means.** RRT stands for Rapidly-exploring Random Tree. It builds a tree of points starting from the start position. At each step it picks a random point in space, finds the nearest tree node, and grows the tree a short step towards that point, but only if the step does not hit an obstacle. The star (*) means the planner also improves the tree: when a new node is added, it checks nearby nodes and reconnects them if a shorter route exists. This rewiring step is what lets RRT* approach the shortest path as more samples are added.

**Why it is used here.** The course has gates that must be passed in order and pillars that must be avoided. RRT* can handle this 3D layout without a grid, and it returns a list of waypoints that are guaranteed to be collision-free when joined by straight lines.

**How it works in this project.**

1. The course is split into legs: start to Gate 1, Gate 1 to Gate 2, and so on, ending at the goal. Each gate centre is a fixed checkpoint, so the route passes through every gate.
2. For each leg, the planner samples points, with a 16% chance of sampling the leg goal directly to speed up convergence. It uses at most 450 iterations per leg, a step size of 0.75 m and a rewiring radius of 1.6 m. The random seed is fixed at 42, so the result is repeatable.
3. A point is accepted only if it stays inside the course bounds and keeps a margin of 0.36 m from pillars and gate frames. This is checked by `is_point_collision_free()` and `is_segment_collision_free()`.
4. After planning, a shortcutting step removes unnecessary waypoints when a direct line between two waypoints is clear.

**Cost.** Each node stores the path length from the start. When choosing a parent or rewiring, the planner picks the connection with the lowest total length, as long as the connecting line is collision-free.

**Result.** On the current course the planner returns 10 waypoints with a path length of 14.73 m.

**Where it is implemented.** `RRTStar3D` in `trajectory.py`, with `plan_course()`, `_plan_leg()` and `_shortcut()`. `tests/test_trajectory.py` checks that the route visits every gate centre and that every segment is collision-free.

The RRT* route is a chain of straight lines with sharp corners. A drone cannot follow sharp corners smoothly, so the next step turns the route into a smooth trajectory.

---

## 4. 7th-order Minimum-Snap trajectory, C^4 continuity and the KKT system

### 4.1 Trajectory versus path

**What it means.** A path is only a curve in space. A trajectory is a curve with a time attached, so it says where the drone should be at every moment, and how fast it should move.

### 4.2 Why minimise snap

**Snap** is the fourth derivative of position with respect to time. The derivatives have familiar names: velocity, acceleration, jerk (rate of change of acceleration) and snap (rate of change of jerk).

For a quadrotor, the rotor thrusts are closely related to snap. A trajectory with low snap therefore needs smoothly changing rotor speeds, which real motors can follow more easily. The Minimum-Snap method comes from Mellinger and Kumar (2011).

The cost that is minimised is the integral of squared snap over the whole flight:

$$
J_{\text{snap}} = \sum_{j=1}^{M}\int_0^{T_j}\left\|\frac{d^4\mathbf{p}_j(t)}{dt^4}\right\|^2 dt
$$

### 4.3 Polynomial segments

The flight is split into $M$ segments, one between each pair of waypoints. On each segment and for each axis (x, y and z), the position is a 7th-order polynomial:

$$
p_j(s) = c_{j,0} + c_{j,1}s + c_{j,2}s^2 + \dots + c_{j,7}s^7, \qquad s = \frac{\tau}{T_j}\in[0,1]
$$

Here $s$ is the normalised time inside the segment, which keeps the numbers well scaled. Seven is the lowest order that can satisfy the boundary and continuity conditions below while leaving freedom to minimise snap. Each segment has 8 coefficients per axis.

### 4.4 Constraints and C^4 continuity

The optimiser must respect these conditions:

- **Waypoint passage:** each segment starts and ends exactly at its waypoints.
- **Rest at the ends:** velocity, acceleration and jerk are zero at the start and at the goal, so the drone starts and stops smoothly.
- **Continuity at inner waypoints:** where two segments meet, velocity, acceleration, jerk and snap must match on both sides. Matching derivatives up to order 4 is called **$C^4$ continuity**. Without it, the reference would jump at the joins and the controller would see sudden commands.

All these conditions are linear in the coefficients, so they can be written as one matrix equation $A\mathbf{c} = \mathbf{b}$.

### 4.5 The KKT system

The cost is quadratic, $J = \mathbf{c}^T Q\mathbf{c}$, where $Q$ is built from the snap of each polynomial. Minimising a quadratic cost with linear equality constraints is solved by the **KKT conditions** (Karush-Kuhn-Tucker). They add one multiplier $\boldsymbol{\lambda}$ per constraint and give one linear system:

$$
\begin{bmatrix} 2Q & A^T \\ A & 0 \end{bmatrix}
\begin{bmatrix} \mathbf{c} \\ \boldsymbol{\lambda} \end{bmatrix}
=
\begin{bmatrix} \mathbf{0} \\ \mathbf{b} \end{bmatrix}
$$

Solving this system gives the optimal coefficients directly, with no iterative search. A very small value ($10^{-10}$) is added to the diagonal of $2Q$ to keep the matrix well conditioned.

### 4.6 Clearance refinement

A Minimum-Snap curve passes through its waypoints, but between waypoints it can bend towards an obstacle. The project therefore checks the curve every 0.02 s using `trajectory_clearance_profile()`. The check measures the gap between the drone's outer radius (0.34 m) and each pillar surface, and the gap between the drone body and each gate frame or leg.

The flown trajectory uses a refined waypoint list of 14 points. It keeps the start, the four gate centres and the goal from the RRT* route, and adds clearance waypoints that pull the curve away from the pillars. Segment durations are shared so that each original leg keeps its total time. The refined waypoints and durations are stored as `CLEARANCE_WAYPOINTS` and `CLEARANCE_DURATIONS`, and returned by `build_clearance_safe_trajectory()`.

**Result.** The final trajectory has 13 segments and lasts 14.90 s. Its peak speed is 2.18 m/s.

**Where it is implemented.** `MinimumSnapTrajectory` in `trajectory.py`: `_solve_axis()` builds and solves the KKT system for each axis, `sample()` returns position, velocity, acceleration, jerk and snap at any time, `sample_grid()` samples the whole flight, and `integrated_squared_snap()` returns the cost. `tests/test_trajectory.py` checks waypoint passage, the rest conditions at the ends and $C^4$ continuity.

The trajectory tells the drone where it should be. The next part estimates where it actually is.

---

## 5. 9-state 3D Extended Kalman Filter

### 5.1 State estimation and dead reckoning

**What it means.** The controller needs the drone's position, velocity and orientation. Sensors are noisy, and some values cannot be measured directly. **State estimation** combines several imperfect sensors into one best estimate.

**Dead reckoning** is the simplest approach: start from a known position and keep adding the motion measured by the IMU. The problem is that IMU readings have small constant errors called **biases**. When these are integrated, the velocity error grows with time and the position error grows roughly with time squared. In this project the simulated accelerometer bias is about 0.14 m/s² on the x axis, and the dead-reckoning position ends with an RMSE of 13.96 m.

### 5.2 The 9-state vector

The EKF estimates nine values:

$$
\mathbf{x} = [p_x,\ p_y,\ p_z,\ v_x,\ v_y,\ v_z,\ \phi,\ \theta,\ \psi]^T
$$

These are the 3D position, the 3D velocity, and the roll, pitch and yaw angles. It also keeps a 9x9 covariance matrix $P$, which describes how uncertain each estimate is and how the errors are related.

### 5.3 Prediction step

The IMU gives the **specific force** in the body frame (acceleration plus the effect of gravity) and the angular velocity. The filter rotates the specific force into the world frame and removes gravity:

$$
\mathbf{a}_w = R(\phi,\theta,\psi)\,\tilde{\mathbf{a}}_b + \mathbf{g}, \qquad \mathbf{g} = [0, 0, -g]^T
$$

It then moves the estimate forward by one time step $\Delta t$:

$$
\mathbf{p} \leftarrow \mathbf{p} + \mathbf{v}\Delta t + \tfrac{1}{2}\mathbf{a}_w\Delta t^2, \qquad
\mathbf{v} \leftarrow \mathbf{v} + \mathbf{a}_w\Delta t
$$

The Euler angles are updated with the matrix $W(\phi,\theta)$, which converts body angular rates into Euler angle rates.

Because this motion model is nonlinear, a normal Kalman filter cannot be used. The **Extended** Kalman Filter instead uses a **Jacobian**, the matrix of partial derivatives of the motion model with respect to the state, written $F_k$. It is used to carry the uncertainty forward:

$$
P \leftarrow F_k P F_k^T + Q
$$

Here $Q$ is the process noise covariance, which represents IMU noise. In this code the Jacobian is computed analytically from the derivatives of $R$ with respect to roll, pitch and yaw (`_dR_d_euler()`), not by finite differences.

### 5.4 Measurement updates

When a sensor reading arrives, the filter compares it with what it expected. The difference is the **innovation** $\mathbf{y}$. The **Kalman gain** $K$ decides how much to trust the reading compared with the prediction:

$$
S = HPH^T + R_{\text{meas}}, \qquad K = PH^T S^{-1}, \qquad \mathbf{x} \leftarrow \mathbf{x} + K\mathbf{y}
$$

$H$ is the measurement Jacobian, which maps the state to the expected measurement, and $R_{\text{meas}}$ is the sensor noise covariance.

The sensors and their rates are:

| Sensor | Measures | Rate | Used by |
| :--- | :--- | :--- | :--- |
| IMU (accelerometer + gyroscope) | specific force, angular velocity | 240 Hz | prediction |
| Barometer | altitude $p_z$ | 20 Hz | update |
| Magnetometer | yaw $\psi$ | 20 Hz | update |
| Visual beacons | range, azimuth, elevation to a fixed beacon | 10 Hz, only within 6.2 m | update |

For a beacon at position $\mathbf{b}$, with $\Delta x = b_x - p_x$ and so on, the expected measurement is

$$
\rho = \sqrt{\Delta x^2 + \Delta y^2 + \Delta z^2}, \quad
\alpha = \operatorname{atan2}(\Delta y, \Delta x) - \psi, \quad
\varepsilon = \operatorname{atan2}\!\left(\Delta z, \sqrt{\Delta x^2 + \Delta y^2}\right)
$$

Beacon readings correct the horizontal position, which the barometer cannot do. This is the main reason the EKF position stays close to the truth.

### 5.5 Joseph-form covariance update

After an update, the covariance can be written as $P \leftarrow (I - KH)P$. With floating-point rounding, this short form can sometimes produce a matrix that is slightly non-symmetric or has negative eigenvalues, which is not valid for a covariance. The **Joseph form** avoids this:

$$
P \leftarrow (I - KH)\,P\,(I - KH)^T + K R_{\text{meas}} K^T
$$

Both terms are symmetric and positive, so $P$ stays symmetric and positive semi-definite. The code also replaces $P$ by $(P + P^T)/2$ after each step. It is implemented in `EKF3D._joseph_update()`.

### 5.6 Angle wrapping

Angles repeat every $2\pi$. If the estimated yaw is 179 degrees and the measured yaw is -179 degrees, the plain difference is -358 degrees, although the real difference is only 2 degrees. **Angle wrapping** converts a difference to the range $[-\pi, \pi]$:

$$
\operatorname{wrap}(\alpha) = \operatorname{atan2}(\sin\alpha, \cos\alpha)
$$

The filter wraps yaw and roll, the magnetometer innovation and the beacon azimuth and elevation innovations. Pitch is clipped to $[-1.35, 1.35]$ rad to stay away from the Euler angle singularity.

### 5.7 Mahalanobis distance and chi-squared gating

Some beacon readings are wrong, for example because of a false detection. If the filter accepts them, the estimate jumps. The **Mahalanobis distance** measures how far a reading is from the prediction, scaled by the expected uncertainty:

$$
d_M^2 = \mathbf{y}^T S^{-1} \mathbf{y}
$$

If the reading is consistent with the noise model, $d_M^2$ follows a chi-squared distribution with degrees of freedom equal to the number of measured values. A beacon reading has 3 values, so the threshold is $\chi^2_{0.99,\,3} = 11.345$. A reading above this value is treated as an outlier and ignored. In the benchmark, 24 beacon readings were rejected and 808 were accepted.

**Result.** The EKF reaches a 3D position RMSE of 0.0331 m, which is 99.76% lower than dead reckoning.

**Where it is implemented.** `EKF3D` in `ekf_3d.py`: `predict()`, `update_barometer()`, `update_magnetometer()`, `update_beacon()` and `_joseph_update()`. The simulated sensors and the comparison with dead reckoning are in `run_ekf_localization_benchmark()` in `sim_3d.py`. `tests/test_ekf_3d.py` checks outlier rejection and that the covariance stays valid.

With a reference trajectory and an estimate of the current state, the controller can now compute the motor commands. Controllers in the benchmark use the true PyBullet state, and the EKF is evaluated separately as the localisation method.

---

## 6. Flight controllers: Cascaded PID, 12-state LQR and Geometric SE(3)

All three controllers receive the current state and the reference sample (position, velocity, acceleration, jerk and yaw), and return four rotor speeds.

### 6.1 Cascaded PID

**What it means.** PID stands for Proportional, Integral, Derivative. The **proportional** term reacts to the current error, the **integral** term reacts to error that builds up over time, and the **derivative** term reacts to how fast the error changes. **Cascaded** means two loops: an outer loop for position and an inner loop for attitude.

**How it works here.**

1. The outer loop computes a desired acceleration:

$$
\mathbf{a}_{des} = K_p\,\mathbf{e}_p + K_d\,\mathbf{e}_v + K_i\!\int\mathbf{e}_p\,dt + 0.65\,\mathbf{a}_r + g\,\mathbf{e}_3
$$

2. Using small-angle approximations, the horizontal accelerations are turned into desired pitch and roll angles, limited to about 30 degrees.
3. The thrust is $f = m\,a_{des,z}/(\cos\phi\cos\theta)$, which compensates for the loss of vertical thrust when the drone tilts.
4. The inner loop is a PD controller on the Euler angle errors and angular rates, and outputs the body torques.

**Limitation.** The small-angle mapping and Euler angle errors are only accurate for small tilts. During a strong gust the drone tilts more, so the commands become less accurate.

### 6.2 12-state discrete-time LQR

**What it means.** LQR stands for Linear Quadratic Regulator. It is a controller for a linear system that minimises a cost which balances tracking error against control effort.

**Model.** The 12-state model is

$$
\mathbf{x} = [p_x, p_y, p_z, v_x, v_y, v_z, \phi, \theta, \psi, p, q, r]^T, \qquad
\mathbf{u} = [\Delta f, \tau_x, \tau_y, \tau_z]^T
$$

The model is the nonlinear dynamics **linearised around hover**, where the drone is level and the thrust equals its weight. For small tilts, pitch causes forward acceleration ($+g\,\theta$) and roll causes sideways acceleration ($-g\,\phi$). `linearized_hover_matrices()` in `dynamics.py` builds the continuous model and converts it to discrete time with an exact zero-order hold, using a matrix exponential.

**Cost and DARE.** The cost is

$$
J = \sum_{k=0}^{\infty}\left(\mathbf{x}_k^T Q\,\mathbf{x}_k + \mathbf{u}_k^T R\,\mathbf{u}_k\right)
$$

$Q$ penalises state error and $R$ penalises control effort. The optimal feedback is $\mathbf{u} = -K\mathbf{x}$, where $K$ comes from the solution $P$ of the **Discrete Algebraic Riccati Equation (DARE)**:

$$
P = A_d^T P A_d - A_d^T P B_d (R + B_d^T P B_d)^{-1} B_d^T P A_d + Q
$$

$$
K = (R + B_d^T P B_d)^{-1} B_d^T P A_d
$$

The code solves the DARE with `scipy.linalg.solve_discrete_are`. A small integral trim on position is added to handle steady wind and the mass change after the payload drop. The reference acceleration is used as a feedforward tilt.

**Limitation.** The linear model is only accurate near hover. Large tilts and fast rotations during gusts move the drone away from that region.

### 6.3 Nonlinear Geometric SE(3) control

**What it means.** This controller, from Lee, Leok and McClamroch, works with rotation matrices on SO(3) instead of Euler angles. It does not rely on small-angle approximations.

**Step 1: desired thrust vector.** From the position error $\mathbf{e}_x = \mathbf{p} - \mathbf{p}_r$ and velocity error $\mathbf{e}_v = \mathbf{v} - \mathbf{v}_r$:

$$
\mathbf{F}_d = -k_x\mathbf{e}_x - k_v\mathbf{e}_v - k_I\mathbf{e}_I + mg\,\mathbf{e}_3 + m\mathbf{a}_r + C_d\mathbf{v}_r
$$

The integral term $\mathbf{e}_I$ accumulates $\mathbf{e}_x + 0.25\,\mathbf{e}_v$ and is clipped to $[-1.8, 1.8]$, so it can cancel steady disturbances without growing without limit.

**Step 2: desired attitude.** The direction of $\mathbf{F}_d$ gives the desired body vertical axis $\mathbf{b}_{3d} = \mathbf{F}_d/\|\mathbf{F}_d\|$. Together with the desired yaw, this builds the desired rotation $R_d = [\mathbf{b}_{1d}, \mathbf{b}_{2d}, \mathbf{b}_{3d}]$. The scalar thrust is the part of $\mathbf{F}_d$ along the current body axis, $f = \mathbf{F}_d\cdot(R\mathbf{e}_3)$.

**Step 3: attitude error on SO(3).**

$$
\mathbf{e}_R = \frac{1}{2}\left(R_d^T R - R^T R_d\right)^\vee, \qquad
\mathbf{e}_\Omega = \boldsymbol{\Omega} - R^T R_d\,\boldsymbol{\Omega}_d
$$

$\mathbf{e}_R$ measures the rotation needed to go from the current attitude to the desired one. $\boldsymbol{\Omega}_d$ is a feedforward angular velocity computed from the reference jerk, using differential flatness.

**Step 4: torque.**

$$
\boldsymbol{\tau} = -k_R\mathbf{e}_R - k_\Omega\mathbf{e}_\Omega + \boldsymbol{\Omega}\times(J\boldsymbol{\Omega})
$$

The last term cancels the gyroscopic torque in the dynamics.

### 6.4 Why Geometric SE(3) performs best here

The benchmark results show the difference clearly:

| Controller | 3D tracking RMSE | Wind gust peak error | Payload drop peak error |
| :--- | ---: | ---: | ---: |
| Cascaded PID | 0.2015 m | 0.3965 m | 0.3351 m |
| 12-state LQR | 0.1137 m | 0.3060 m | 0.1530 m |
| Geometric SE(3) | 0.0706 m | 0.2138 m | 0.1109 m |

There are three main reasons:

1. **No small-angle assumption.** The wind gusts reach about 3.5 N and 3.7 N, which tilts the drone noticeably. PID uses small-angle tilt mapping and Euler angle errors, and LQR is designed around hover. The SE(3) controller uses the exact rotation error, so its attitude correction stays correct at larger tilts.
2. **Feedforward from the trajectory.** The SE(3) controller uses the reference acceleration in $\mathbf{F}_d$ and the reference jerk for $\boldsymbol{\Omega}_d$. It starts turning before the error grows, which helps on the curved parts of the path.
3. **Integral disturbance correction and drag compensation.** When the 0.25 kg payload is released at 8.8 s, the drone suddenly needs less thrust to hover, and it rises above the reference. The bounded integral term learns this change and corrects the thrust. The drag term $C_d\mathbf{v}_r$ also compensates for air drag along the path.

LQR has the lowest torque RMS (0.0308 N·m), so it uses the smoothest control effort, but its tracking error is higher than SE(3).

**Where it is implemented.** `CascadedPIDController`, `LQRController` and `GeometricSE3Controller` in `controllers.py`. `tests/test_controllers.py` checks that all three fly the course without collisions and that SE(3) has the lowest RMSE.

---

## 7. PyBullet simulation, collision checking and clearance margins

**What PyBullet does.** PyBullet is a physics engine. It models rigid bodies with mass, inertia, gravity, contacts and friction, and moves them forward in small time steps. Here the time step is $1/240$ s, so the physics runs at 240 Hz.

**One simulation step.** In `step_physics()`:

1. Each rotor speed is converted to a thrust $k_F\omega_i^2$, applied upwards at that rotor's position in the body frame.
2. The rotor reaction torques and the wind torque are applied as a body torque.
3. Air drag and the wind force are applied at the centre of the drone in the world frame.
4. PyBullet advances one step, and the contact points are checked.

**Disturbances.** Two gusts are applied with a smooth raised-cosine shape, so they rise and fall gradually: gust 1 from 4.6 s to 5.8 s and gust 2 from 11.2 s to 12.4 s. The payload is attached with a fixed constraint and released at 8.8 s by removing that constraint, after which it falls under gravity.

**Collision checking.** Every pillar is a cylinder and every gate bar and leg is a box. Each one has a collision shape with the same size as its visual shape. After each physics step, the simulator asks PyBullet for contact points between the drone (and the attached cargo) and every obstacle. Each step with a contact counts as one collision step. `collision_steps` in the benchmark is the total count.

**Clearance margins.** A flight can avoid contact but still pass very close to an obstacle. The clearance checks measure the free gap:

- **Pillar gap:** horizontal distance from the drone centre to the pillar axis, minus the pillar radius, minus the drone outer radius of 0.34 m.
- **Gate gap:** distance between the drone body (modelled as a short vertical cylinder) and the nearest gate frame bar or leg.

The planned trajectory is sampled every 0.02 s for this check. On the planned path the smallest pillar gap is 0.252 m. In the simulated flights, the smallest pillar gaps are 0.242 m (Geometric SE(3)), 0.280 m (LQR) and 0.316 m (PID).

**Where it is implemented.** `QuadrotorPyBulletSim` in `sim_3d.py`, including `step_physics()`, `run_flight()`, `min_obstacle_distance()` and `obstacle_shape_report()`. The clearance functions `gate_obstacle_boxes()`, `trajectory_clearance_profile()` and `build_clearance_safe_trajectory()` are in `trajectory.py`. `tests/test_clearance.py` checks the trajectory clearance, the collision shapes and the flight clearance.

---

## 8. 60-Second Project Walkthrough (STAR)

**Situation.** Autonomous drones need planning, state estimation and control to work together, and many student projects test only one of these parts. I wanted a project that shows the full chain in one 3D physics simulation, and that compares controllers fairly under the same disturbances.

**Task.** My task was to build a 6-DOF quadrotor simulation from scratch in Python, with no hardware, and to fly it through four gates and around five pillars while it faces two wind gusts and drops a 0.25 kg payload mid-flight. I also wanted clear numbers that show how well each part works.

**Action.** I generated the drone model as a URDF file and simulated it in PyBullet at 240 Hz. I planned the route with 3D RRT*, then generated a smooth Minimum-Snap trajectory and checked it every 0.02 s so that it keeps a safe gap from every pillar and gate. For localisation, I built a 9-state Extended Kalman Filter that fuses the IMU, barometer, magnetometer and beacon readings, with outlier rejection. Finally, I implemented three controllers, Cascaded PID, 12-state LQR and Geometric SE(3), and flew all three on the same mission.

**Result.** The EKF reached a 3D position RMSE of 3.31 cm, while dead reckoning drifted to 13.96 m. Geometric SE(3) had the lowest tracking RMSE at 7.1 cm, which is 64.9% lower than PID and 37.9% lower than LQR. All three controllers finished the course with zero collisions, and the planned path keeps at least 0.25 m of free gap from every pillar. The project is fully reproducible from `scripts/run_benchmarks.py`.

---

## 9. Quick Glossary

| Term | Plain-English meaning |
| :--- | :--- |
| 6-DOF | Six degrees of freedom: movement along three axes and rotation about three axes. |
| SE(3) | The set of all 3D poses, each made of a position and a rotation. |
| SO(3) | The set of all 3D rotation matrices. |
| Euler angles | Roll, pitch and yaw; simple to read but they have singularities at certain angles. |
| URDF | Unified Robot Description Format, an XML file that describes a robot's links, shapes, mass and joints. |
| RRT* | A sampling-based planner that grows a random tree and rewires it to find shorter collision-free paths. |
| Waypoint | A point in 3D space that the route or trajectory must pass through. |
| Snap | The fourth derivative of position with respect to time. |
| Minimum-Snap | A method that chooses a smooth polynomial trajectory with the lowest total squared snap. |
| $C^4$ continuity | Position and its first four derivatives match where two trajectory segments meet. |
| KKT | Karush-Kuhn-Tucker conditions, which turn a constrained optimisation problem into equations that can be solved directly. |
| EKF | Extended Kalman Filter, a state estimator for nonlinear systems that uses Jacobians to update uncertainty. |
| IMU | Inertial Measurement Unit, a sensor with an accelerometer and a gyroscope. |
| Dead reckoning | Estimating position by integrating motion sensors only, which drifts over time. |
| Jacobian | A matrix of partial derivatives that describes how a function's outputs change with its inputs. |
| Covariance | A matrix that describes the uncertainty of an estimate and how the errors are related. |
| Joseph form | A numerically stable formula for updating the Kalman filter covariance so it stays symmetric and valid. |
| Angle wrapping | Converting an angle difference into the range $-\pi$ to $\pi$ so that jumps at $\pm\pi$ are handled correctly. |
| Mahalanobis distance | A distance that scales the difference between a measurement and a prediction by the expected uncertainty. |
| Chi-squared ($\chi^2$) gating | Rejecting a measurement as an outlier when its Mahalanobis distance is above a chi-squared threshold. |
| RMSE | Root Mean Square Error, the square root of the average squared error over a whole run. |
| PID | Proportional-Integral-Derivative feedback control. |
| LQR | Linear Quadratic Regulator, an optimal feedback controller for linear systems. |
| DARE | Discrete Algebraic Riccati Equation, the equation solved to find the optimal LQR gain. |
| Geometric SE(3) control | A nonlinear controller that computes attitude error directly from rotation matrices. |
| Differential flatness | A property of quadrotors that lets attitude and rotor commands be computed from the planned position and its derivatives. |
| Feedforward | A control term computed from the reference trajectory instead of from the measured error. |
| PyBullet | A physics engine that simulates rigid-body motion, contacts and collisions. |
| Clearance | The free gap between the drone body and the nearest obstacle surface. |
