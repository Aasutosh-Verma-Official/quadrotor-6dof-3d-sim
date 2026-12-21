"""6-DOF Newton-Euler quadrotor dynamics on SE(3), rotor allocation, and hover linearization."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from quadrotor_sim.config import QuadrotorParams


def hat(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix map R^3 -> so(3)."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=float,
    )


def vee(S: np.ndarray) -> np.ndarray:
    """Inverse skew-symmetric map so(3) -> R^3."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]], dtype=float)


def euler_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX Euler angles (roll, pitch, yaw) to rotation matrix R in SO(3)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def rotmat_to_euler(R: np.ndarray) -> np.ndarray:
    """Extract ZYX Euler angles [roll, pitch, yaw] from rotation matrix R."""
    sp = np.clip(-R[2, 0], -1.0, 1.0)
    pitch = float(np.arcsin(sp))
    roll = float(np.arctan2(R[2, 1], R[2, 2]))
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return np.array([roll, pitch, yaw], dtype=float)


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert PyBullet quaternion [x, y, z, w] to rotation matrix R in SO(3)."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to (-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class QuadrotorDynamics:
    """6-DOF X-configuration quadrotor dynamics, motor allocation, and hover linearization."""

    def __init__(self, params: QuadrotorParams | None = None) -> None:
        self.params = params or QuadrotorParams()
        self.J = self.params.inertia_matrix
        self.J_inv = np.linalg.inv(self.J)
        self.M = self._build_allocation_matrix()
        self.M_inv = np.linalg.inv(self.M)

        # Rotor hub positions in body frame (+x forward, +y left, +z up)
        d = self.params.arm_offset
        self.rotor_positions = np.array(
            [
                [+d, +d, 0.0],  # Rotor 1: Front-Left  (CW,  reaction yaw -1)
                [+d, -d, 0.0],  # Rotor 2: Front-Right (CCW, reaction yaw +1)
                [-d, -d, 0.0],  # Rotor 3: Rear-Right  (CW,  reaction yaw -1)
                [-d, +d, 0.0],  # Rotor 4: Rear-Left   (CCW, reaction yaw +1)
            ],
            dtype=float,
        )
        self.rotor_spin_dirs = np.array([-1.0, +1.0, -1.0, +1.0], dtype=float)

    def _build_allocation_matrix(self) -> np.ndarray:
        """Build 4x4 allocation matrix M mapping [w1^2, w2^2, w3^2, w4^2]^T -> [f, tx, ty, tz]^T."""
        kf = self.params.kf
        km = self.params.km
        d = self.params.arm_offset
        return np.array(
            [
                [kf, kf, kf, kf],
                [+d * kf, -d * kf, -d * kf, +d * kf],
                [-d * kf, -d * kf, +d * kf, +d * kf],
                [-km, +km, -km, +km],
            ],
            dtype=float,
        )

    def wrench_to_rotor_speeds(self, thrust: float, torque: np.ndarray) -> np.ndarray:
        """Map desired [thrust, tau_x, tau_y, tau_z] to saturated rotor speeds omega (rad/s)."""
        wrench = np.array([thrust, torque[0], torque[1], torque[2]], dtype=float)
        omega_sq = self.M_inv @ wrench
        w_min_sq = self.params.omega_min ** 2
        w_max_sq = self.params.omega_max ** 2
        omega_sq_clipped = np.clip(omega_sq, w_min_sq, w_max_sq)
        return np.sqrt(omega_sq_clipped)

    def rotor_speeds_to_wrench(self, omega: np.ndarray) -> tuple[float, np.ndarray]:
        """Map rotor speeds omega (rad/s) to total thrust f and body torque tau."""
        omega_clipped = np.clip(np.asarray(omega, dtype=float), self.params.omega_min, self.params.omega_max)
        wrench = self.M @ (omega_clipped ** 2)
        return float(wrench[0]), wrench[1:4].copy()

    def rotor_forces_and_torques(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return per-rotor thrust forces f_i = kf * w_i^2 and yaw reaction torques tau_i."""
        omega_clipped = np.clip(np.asarray(omega, dtype=float), self.params.omega_min, self.params.omega_max)
        w2 = omega_clipped ** 2
        forces = self.params.kf * w2
        yaw_torques = self.rotor_spin_dirs * self.params.km * w2
        return forces, yaw_torques

    def state_derivatives(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        R: np.ndarray,
        omega_body: np.ndarray,
        rotor_speeds: np.ndarray,
        mass: float | None = None,
        ext_force_world: np.ndarray | None = None,
        ext_torque_body: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute continuous-time 6-DOF Newton-Euler derivatives on SE(3)."""
        m = self.params.total_mass if mass is None else float(mass)
        f, tau = self.rotor_speeds_to_wrench(rotor_speeds)
        e3 = np.array([0.0, 0.0, 1.0])

        f_ext = np.zeros(3) if ext_force_world is None else np.asarray(ext_force_world, dtype=float)
        t_ext = np.zeros(3) if ext_torque_body is None else np.asarray(ext_torque_body, dtype=float)

        dp = vel.copy()
        dv = (
            -self.params.gravity * e3
            + (f / m) * (R @ e3)
            - (self.params.drag_matrix @ vel) / m
            + f_ext / m
        )
        dR = R @ hat(omega_body)
        domega = self.J_inv @ (-np.cross(omega_body, self.J @ omega_body) + tau + t_ext)
        return dp, dv, dR, domega

    def linearized_hover_matrices(
        self, dt: float, mass: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return discrete-time linearized hover state-space matrices (A_d, B_d) for 12-state LQR.

        State x = [px, py, pz, vx, vy, vz, phi, theta, psi, p, q, r]^T
        Input u = [delta_f, tau_x, tau_y, tau_z]^T around hover f_0 = m * g.
        """
        m = self.params.total_mass if mass is None else float(mass)
        g = self.params.gravity
        cd = self.params.drag_xyz

        A = np.zeros((12, 12), dtype=float)
        # Position kinematics
        A[0, 3] = 1.0
        A[1, 4] = 1.0
        A[2, 5] = 1.0
        # Linearized translational dynamics around hover
        A[3, 3] = -cd[0] / m
        A[3, 7] = g          # pitch -> +x acceleration
        A[4, 4] = -cd[1] / m
        A[4, 6] = -g         # roll  -> -y acceleration
        A[5, 5] = -cd[2] / m
        # Attitude kinematics
        A[6, 9] = 1.0
        A[7, 10] = 1.0
        A[8, 11] = 1.0

        B = np.zeros((12, 4), dtype=float)
        B[5, 0] = 1.0 / m
        B[9, 1] = 1.0 / self.params.ixx
        B[10, 2] = 1.0 / self.params.iyy
        B[11, 3] = 1.0 / self.params.izz

        # Exact zero-order hold discretization via block matrix exponential
        n, k = 12, 4
        M_exp = np.zeros((n + k, n + k), dtype=float)
        M_exp[:n, :n] = A * dt
        M_exp[:n, n:] = B * dt
        E = expm(M_exp)
        return E[:n, :n], E[:n, n:]
