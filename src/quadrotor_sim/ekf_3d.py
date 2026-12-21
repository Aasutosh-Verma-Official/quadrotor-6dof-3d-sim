"""9-State 3D Extended Kalman Filter fusing noisy IMU, barometer, magnetometer, and 3D visual beacons."""

from __future__ import annotations

import numpy as np

from quadrotor_sim.dynamics import euler_to_rotmat, wrap_angle


class EKF3D:
    """3D EKF estimating x = [px, py, pz, vx, vy, vz, roll, pitch, yaw]^T.

    Prediction uses 6-DOF IMU specific force and angular velocity.
    Updates fuse:
      1. Barometer altitude z_baro = pz + v_baro
      2. Magnetometer heading z_mag = yaw + v_mag
      3. Sparse 3D visual-beacon range-azimuth-elevation measurements with Mahalanobis gating.
    """

    def __init__(
        self,
        initial_state: np.ndarray,
        gravity: float = 9.81,
        process_noise_acc: float = 0.28,
        process_noise_gyro: float = 0.035,
        baro_std: float = 0.09,
        mag_std: float = 0.04,
        beacon_range_std: float = 0.06,
        beacon_angle_std: float = 0.025,
        mahalanobis_threshold: float = 11.345,  # chi^2_{0.99, df=3}
    ) -> None:
        self.x = np.asarray(initial_state, dtype=float).copy()
        if self.x.shape != (9,):
            raise ValueError("initial_state must have shape (9,)")

        self.g = float(gravity)
        self.P = np.diag([0.04, 0.04, 0.04, 0.05, 0.05, 0.05, 0.01, 0.01, 0.01])

        self.sigma_a = float(process_noise_acc)
        self.sigma_g = float(process_noise_gyro)
        self.R_baro = np.array([[baro_std ** 2]], dtype=float)
        self.R_mag = np.array([[mag_std ** 2]], dtype=float)
        self.R_beacon = np.diag(
            [beacon_range_std ** 2, beacon_angle_std ** 2, beacon_angle_std ** 2]
        )
        self.mahalanobis_threshold = float(mahalanobis_threshold)
        self.accepted_beacon_updates = 0
        self.rejected_beacon_updates = 0

    @staticmethod
    def _dR_d_euler(roll: float, pitch: float, yaw: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Analytical partial derivatives of ZYX rotation matrix R wrt (roll, pitch, yaw)."""
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)

        dR_dphi = np.array(
            [
                [0.0, cy * sp * cr + sy * sr, -cy * sp * sr + sy * cr],
                [0.0, sy * sp * cr - cy * sr, -sy * sp * sr - cy * cr],
                [0.0, cp * cr, -cp * sr],
            ],
            dtype=float,
        )
        dR_dtheta = np.array(
            [
                [-cy * sp, cy * cp * sr, cy * cp * cr],
                [-sy * sp, sy * cp * sr, sy * cp * cr],
                [-cp, -sp * sr, -sp * cr],
            ],
            dtype=float,
        )
        dR_dpsi = np.array(
            [
                [-sy * cp, -sy * sp * sr - cy * cr, -sy * sp * cr + cy * sr],
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [0.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        return dR_dphi, dR_dtheta, dR_dpsi

    @staticmethod
    def _euler_rate_matrix(roll: float, pitch: float) -> np.ndarray:
        """Matrix W(roll, pitch) mapping body angular rates [p, q, r] to Euler rates."""
        sr, cr = np.sin(roll), np.cos(roll)
        cp = np.cos(pitch)
        cp_safe = np.sign(cp) * max(abs(cp), 1e-3) if cp != 0.0 else 1e-3
        tp = np.sin(pitch) / cp_safe
        return np.array(
            [
                [1.0, sr * tp, cr * tp],
                [0.0, cr, -sr],
                [0.0, sr / cp_safe, cr / cp_safe],
            ],
            dtype=float,
        )

    def predict(self, accel_body: np.ndarray, gyro_body: np.ndarray, dt: float) -> None:
        """EKF prediction step driven by 6-DOF IMU measurements."""
        a_b = np.asarray(accel_body, dtype=float)
        w_b = np.asarray(gyro_body, dtype=float)
        phi, theta, psi = float(self.x[6]), float(self.x[7]), float(self.x[8])

        R = euler_to_rotmat(phi, theta, psi)
        g_vec = np.array([0.0, 0.0, -self.g], dtype=float)
        a_world = R @ a_b + g_vec

        # State propagation
        self.x[0:3] += self.x[3:6] * dt + 0.5 * a_world * (dt ** 2)
        self.x[3:6] += a_world * dt

        W = self._euler_rate_matrix(phi, theta)
        euler_dot = W @ w_b
        self.x[6] = wrap_angle(phi + euler_dot[0] * dt)
        self.x[7] = float(np.clip(theta + euler_dot[1] * dt, -1.35, 1.35))
        self.x[8] = wrap_angle(psi + euler_dot[2] * dt)

        # Analytical state transition Jacobian F_k = df/dx
        F = np.eye(9, dtype=float)
        F[0:3, 3:6] = np.eye(3) * dt

        dR_dphi, dR_dtheta, dR_dpsi = self._dR_d_euler(phi, theta, psi)
        da_dphi = dR_dphi @ a_b
        da_dtheta = dR_dtheta @ a_b
        da_dpsi = dR_dpsi @ a_b

        F[0:3, 6] = 0.5 * da_dphi * (dt ** 2)
        F[0:3, 7] = 0.5 * da_dtheta * (dt ** 2)
        F[0:3, 8] = 0.5 * da_dpsi * (dt ** 2)
        F[3:6, 6] = da_dphi * dt
        F[3:6, 7] = da_dtheta * dt
        F[3:6, 8] = da_dpsi * dt

        # Process noise covariance Q
        q_pos = (0.5 * self.sigma_a * dt * dt) ** 2
        q_vel = (self.sigma_a * dt) ** 2
        q_ang = (self.sigma_g * dt) ** 2
        Q = np.diag(
            [
                q_pos + 1e-6,
                q_pos + 1e-6,
                q_pos + 1e-6,
                q_vel + 1e-5,
                q_vel + 1e-5,
                q_vel + 1e-5,
                q_ang + 1e-6,
                q_ang + 1e-6,
                q_ang + 1e-6,
            ]
        )

        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def _joseph_update(self, H: np.ndarray, y: np.ndarray, R_meas: np.ndarray) -> None:
        """Numerically stable Joseph-form Kalman measurement update."""
        S = H @ self.P @ H.T + R_meas
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[6] = wrap_angle(self.x[6])
        self.x[7] = float(np.clip(self.x[7], -1.35, 1.35))
        self.x[8] = wrap_angle(self.x[8])
        I_KH = np.eye(9) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_meas @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def update_barometer(self, z_alt: float) -> None:
        """Fuse barometer altitude measurement."""
        H = np.zeros((1, 9), dtype=float)
        H[0, 2] = 1.0
        y = np.array([float(z_alt) - self.x[2]], dtype=float)
        self._joseph_update(H, y, self.R_baro)

    def update_magnetometer(self, z_yaw: float) -> None:
        """Fuse magnetometer heading measurement with angle wrapping."""
        H = np.zeros((1, 9), dtype=float)
        H[0, 8] = 1.0
        y = np.array([wrap_angle(float(z_yaw) - self.x[8])], dtype=float)
        self._joseph_update(H, y, self.R_mag)

    def update_beacon(self, beacon_pos: np.ndarray, z_meas: np.ndarray) -> bool:
        """Fuse 3D visual-beacon [range, azimuth, elevation] with Mahalanobis outlier gating."""
        b = np.asarray(beacon_pos, dtype=float)
        dx = float(b[0] - self.x[0])
        dy = float(b[1] - self.x[1])
        dz = float(b[2] - self.x[2])

        rho_xy_sq = max(dx * dx + dy * dy, 1e-6)
        rho_xy = float(np.sqrt(rho_xy_sq))
        rho_sq = max(rho_xy_sq + dz * dz, 1e-6)
        rho = float(np.sqrt(rho_sq))

        # Predicted measurement h(x)
        h_range = rho
        h_az = wrap_angle(float(np.arctan2(dy, dx)) - self.x[8])
        h_el = float(np.arctan2(dz, rho_xy))

        # Innovation with angle wrapping
        y = np.array(
            [
                float(z_meas[0]) - h_range,
                wrap_angle(float(z_meas[1]) - h_az),
                wrap_angle(float(z_meas[2]) - h_el),
            ],
            dtype=float,
        )

        # Analytical measurement Jacobian H in R^{3 x 9}
        H = np.zeros((3, 9), dtype=float)
        # d(range)/d(px, py, pz)
        H[0, 0] = -dx / rho
        H[0, 1] = -dy / rho
        H[0, 2] = -dz / rho
        # d(azimuth)/d(px, py, yaw)
        H[1, 0] = dy / rho_xy_sq
        H[1, 1] = -dx / rho_xy_sq
        H[1, 8] = -1.0
        # d(elevation)/d(px, py, pz)
        H[2, 0] = (dx * dz) / (rho_sq * rho_xy)
        H[2, 1] = (dy * dz) / (rho_sq * rho_xy)
        H[2, 2] = -rho_xy / rho_sq

        # Mahalanobis distance gating
        S = H @ self.P @ H.T + self.R_beacon
        d_m2 = float(y.T @ np.linalg.inv(S) @ y)
        if d_m2 > self.mahalanobis_threshold:
            self.rejected_beacon_updates += 1
            return False

        self.accepted_beacon_updates += 1
        self._joseph_update(H, y, self.R_beacon)
        return True

    def position_std(self) -> np.ndarray:
        """Return 1-sigma position standard deviations [sx, sy, sz]."""
        return np.sqrt(np.maximum(np.diag(self.P)[0:3], 0.0))
