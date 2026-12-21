"""Head-to-head 6-DOF quadrotor flight controllers: Cascaded PID, 12-State LQR, and Geometric SE(3)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_discrete_are

from quadrotor_sim.dynamics import QuadrotorDynamics, rotmat_to_euler, vee, wrap_angle
from quadrotor_sim.trajectory import TrajectorySample


@dataclass(frozen=True)
class QuadrotorState:
    """Instantaneous 6-DOF rigid-body state of the quadrotor."""

    pos: np.ndarray        # (3,) world position [m]
    vel: np.ndarray        # (3,) world linear velocity [m/s]
    R: np.ndarray          # (3, 3) rotation matrix body -> world in SO(3)
    omega_body: np.ndarray # (3,) body angular velocity [rad/s]


class CascadedPIDController:
    """Classical cascaded outer-position PID + inner-attitude Euler PD controller."""

    name = "Cascaded PID"

    def __init__(self, dynamics: QuadrotorDynamics) -> None:
        self.dyn = dynamics
        self.m_nom = dynamics.params.total_mass
        self.g = dynamics.params.gravity

        # Outer loop position PID gains
        self.kp_pos = np.array([4.6, 4.6, 8.2], dtype=float)
        self.kd_pos = np.array([3.6, 3.6, 5.4], dtype=float)
        self.ki_pos = np.array([0.45, 0.45, 1.4], dtype=float)

        # Inner loop Euler attitude PD gains
        self.kp_att = np.array([0.52, 0.52, 0.24], dtype=float)
        self.kd_att = np.array([0.11, 0.11, 0.08], dtype=float)

        self.int_err = np.zeros(3, dtype=float)
        self.max_tilt = 0.52  # rad (~30 deg)

    def reset(self) -> None:
        self.int_err[:] = 0.0

    def compute(
        self, state: QuadrotorState, ref: TrajectorySample, dt: float
    ) -> tuple[np.ndarray, float, np.ndarray]:
        pos_err = ref.pos - state.pos
        vel_err = ref.vel - state.vel

        self.int_err = np.clip(self.int_err + pos_err * dt, -1.5, 1.5)

        # Desired world acceleration (no jerk feedforward, classical cascaded loop)
        acc_des = (
            self.kp_pos * pos_err
            + self.kd_pos * vel_err
            + self.ki_pos * self.int_err
            + 0.65 * ref.acc
        )
        acc_des[2] += self.g

        # Small-angle tilt mapping from desired horizontal acceleration
        roll, pitch, yaw = rotmat_to_euler(state.R)
        cy, sy = np.cos(ref.yaw), np.sin(ref.yaw)
        ax_b = cy * acc_des[0] + sy * acc_des[1]
        ay_b = -sy * acc_des[0] + cy * acc_des[1]

        pitch_des = float(np.clip(ax_b / self.g, -self.max_tilt, self.max_tilt))
        roll_des = float(np.clip(-ay_b / self.g, -self.max_tilt, self.max_tilt))

        # Thrust scaled by cos(roll)*cos(pitch)
        cos_tilt = max(float(np.cos(roll) * np.cos(pitch)), 0.35)
        thrust = float(np.clip(self.m_nom * acc_des[2] / cos_tilt, 0.5, self.dyn.params.max_thrust))

        # Inner Euler attitude PD loop
        att_err = np.array(
            [
                roll_des - roll,
                pitch_des - pitch,
                wrap_angle(ref.yaw - yaw),
            ],
            dtype=float,
        )
        rate_err = np.array([0.0, 0.0, ref.yaw_rate], dtype=float) - state.omega_body
        torque = self.kp_att * att_err + self.kd_att * rate_err

        omega_rotors = self.dyn.wrench_to_rotor_speeds(thrust, torque)
        f_act, tau_act = self.dyn.rotor_speeds_to_wrench(omega_rotors)
        return omega_rotors, f_act, tau_act


class LQRController:
    """12-State Discrete-Time LQR around hover solved via Discrete Algebraic Riccati Equation."""

    name = "12-State LQR"

    def __init__(self, dynamics: QuadrotorDynamics, dt: float = 1.0 / 240.0) -> None:
        self.dyn = dynamics
        self.m_nom = dynamics.params.total_mass
        self.g = dynamics.params.gravity
        self.dt = float(dt)

        A_d, B_d = dynamics.linearized_hover_matrices(self.dt, mass=self.m_nom)
        self.A_d = A_d
        self.B_d = B_d

        # State weights: [px, py, pz, vx, vy, vz, phi, theta, psi, p, q, r]
        Q = np.diag([48.0, 48.0, 70.0, 14.0, 14.0, 20.0, 12.0, 12.0, 8.0, 1.8, 1.8, 1.4])
        # Control weights: [delta_f, tau_x, tau_y, tau_z]
        R = np.diag([0.16, 5.0, 5.0, 6.5])

        P_dare = solve_discrete_are(A_d, B_d, Q, R)
        self.K = np.linalg.solve(R + B_d.T @ P_dare @ B_d, B_d.T @ P_dare @ A_d)
        self.int_pos = np.zeros(3, dtype=float)
        self.ki_trim = np.array([1.2, 1.2, 3.2], dtype=float)

    def reset(self) -> None:
        self.int_pos[:] = 0.0

    def compute(
        self, state: QuadrotorState, ref: TrajectorySample, dt: float
    ) -> tuple[np.ndarray, float, np.ndarray]:
        euler = rotmat_to_euler(state.R)
        pos_err = state.pos - ref.pos
        vel_err = state.vel - ref.vel

        # Light integral trim for persistent wind / payload mass step
        self.int_pos = np.clip(self.int_pos + (-pos_err) * dt, -1.2, 1.2)

        # Linearized hover feedforward tilt from reference acceleration
        pitch_ff = float(np.clip(ref.acc[0] / self.g, -0.45, 0.45))
        roll_ff = float(np.clip(-ref.acc[1] / self.g, -0.45, 0.45))
        thrust_ff = self.m_nom * (self.g + ref.acc[2])

        x_err = np.array(
            [
                pos_err[0],
                pos_err[1],
                pos_err[2],
                vel_err[0],
                vel_err[1],
                vel_err[2],
                euler[0] - roll_ff,
                euler[1] - pitch_ff,
                wrap_angle(euler[2] - ref.yaw),
                state.omega_body[0],
                state.omega_body[1],
                state.omega_body[2] - ref.yaw_rate,
            ],
            dtype=float,
        )

        # Optimal LQR feedback u = -K x_err
        u_fb = -self.K @ x_err

        # Map horizontal integral trim into roll/pitch torque trim + vertical thrust trim
        thrust = float(
            np.clip(
                thrust_ff + u_fb[0] + self.m_nom * self.ki_trim[2] * self.int_pos[2],
                0.5,
                self.dyn.params.max_thrust,
            )
        )
        torque = u_fb[1:4].copy()
        torque[0] += -0.055 * self.ki_trim[1] * self.int_pos[1]
        torque[1] += 0.055 * self.ki_trim[0] * self.int_pos[0]

        omega_rotors = self.dyn.wrench_to_rotor_speeds(thrust, torque)
        f_act, tau_act = self.dyn.rotor_speeds_to_wrench(omega_rotors)
        return omega_rotors, f_act, tau_act


class GeometricSE3Controller:
    """Nonlinear Geometric Tracking Controller on SE(3) (Lee, Leok & McClamroch).

    Uses exact rotation-matrix attitude error e_R = 0.5 * vee(R_d^T R - R^T R_d) on SO(3),
    differential-flatness angular velocity feedforward from trajectory jerk, adaptive integral
    disturbance rejection, and nonlinear gyroscopic cancellation. Singularity-free on SO(3).
    """

    name = "Geometric SE(3)"

    def __init__(self, dynamics: QuadrotorDynamics) -> None:
        self.dyn = dynamics
        self.m_nom = dynamics.params.total_mass
        self.g = dynamics.params.gravity
        self.J = dynamics.J

        # Position & velocity tracking gains
        self.kx = np.array([15.5, 15.5, 19.0], dtype=float)
        self.kv = np.array([8.2, 8.2, 9.8], dtype=float)
        self.ki = np.array([4.8, 4.8, 6.5], dtype=float)

        # Geometric SO(3) attitude & angular-rate gains
        self.kR = np.array([1.35, 1.35, 0.45], dtype=float)
        self.kOmega = np.array([0.22, 0.22, 0.12], dtype=float)

        self.e_int = np.zeros(3, dtype=float)

    def reset(self) -> None:
        self.e_int[:] = 0.0

    def compute(
        self, state: QuadrotorState, ref: TrajectorySample, dt: float
    ) -> tuple[np.ndarray, float, np.ndarray]:
        e3 = np.array([0.0, 0.0, 1.0], dtype=float)
        e_x = state.pos - ref.pos
        e_v = state.vel - ref.vel

        # Bounded integral disturbance estimator (handles wind gusts + payload drop)
        self.e_int = np.clip(self.e_int + (e_x + 0.25 * e_v) * dt, -1.8, 1.8)

        # Desired total thrust vector F_d in world frame (including aerodynamic drag compensation)
        F_d = (
            -self.kx * e_x
            - self.kv * e_v
            - self.ki * self.e_int
            + self.m_nom * self.g * e3
            + self.m_nom * ref.acc
            + self.dyn.params.drag_matrix @ ref.vel
        )
        # Ensure positive upward thrust component to keep b3d well-defined
        F_d[2] = max(float(F_d[2]), 1.5)

        F_norm = float(np.linalg.norm(F_d))
        b3d = F_d / F_norm

        # Construct desired rotation matrix R_d = [b1d, b2d, b3d] in SO(3)
        b1c = np.array([np.cos(ref.yaw), np.sin(ref.yaw), 0.0], dtype=float)
        b2d_raw = np.cross(b3d, b1c)
        b2d_norm = float(np.linalg.norm(b2d_raw))
        if b2d_norm < 1e-6:
            b2d = np.array([0.0, 1.0, 0.0], dtype=float)
        else:
            b2d = b2d_raw / b2d_norm
        b1d = np.cross(b2d, b3d)
        R_d = np.column_stack([b1d, b2d, b3d])

        # Thrust projected onto current body z-axis
        thrust = float(np.clip(np.dot(F_d, state.R @ e3), 0.5, self.dyn.params.max_thrust))

        # Differential flatness feedforward angular velocity from trajectory jerk
        h_omega = (self.m_nom / F_norm) * (ref.jerk - np.dot(b3d, ref.jerk) * b3d)
        omega_d = np.array(
            [
                -float(np.dot(h_omega, b2d)),
                float(np.dot(h_omega, b1d)),
                ref.yaw_rate * float(np.dot(e3, b3d)),
            ],
            dtype=float,
        )

        # Exact attitude error on SO(3) and angular rate error
        e_R = 0.5 * vee(R_d.T @ state.R - state.R.T @ R_d)
        e_Omega = state.omega_body - (state.R.T @ R_d @ omega_d)

        # Nonlinear moment law with gyroscopic cancellation
        gyro_comp = np.cross(state.omega_body, self.J @ state.omega_body)
        torque = -self.kR * e_R - self.kOmega * e_Omega + gyro_comp

        omega_rotors = self.dyn.wrench_to_rotor_speeds(thrust, torque)
        f_act, tau_act = self.dyn.rotor_speeds_to_wrench(omega_rotors)
        return omega_rotors, f_act, tau_act
