"""Unit tests for 6-DOF Newton-Euler quadrotor dynamics, allocation matrix, and hover linearization."""

import numpy as np
from scipy.linalg import solve_discrete_are

from quadrotor_sim.config import QuadrotorParams
from quadrotor_sim.dynamics import (
    QuadrotorDynamics,
    euler_to_rotmat,
    hat,
    quat_xyzw_to_rotmat,
    rotmat_to_euler,
    vee,
)


def test_allocation_matrix_invertibility_and_roundtrip():
    dyn = QuadrotorDynamics()
    assert abs(np.linalg.det(dyn.M)) > 1e-22
    np.testing.assert_allclose(dyn.M @ dyn.M_inv, np.eye(4), atol=1e-12)

    # Round-trip within unsaturated motor bounds
    f_des = dyn.params.total_mass * dyn.params.gravity
    tau_des = np.array([0.08, -0.06, 0.015])
    omega = dyn.wrench_to_rotor_speeds(f_des, tau_des)
    f_out, tau_out = dyn.rotor_speeds_to_wrench(omega)
    assert np.isclose(f_out, f_des, atol=1e-6)
    np.testing.assert_allclose(tau_out, tau_des, atol=1e-6)


def test_motor_saturation_bounds():
    dyn = QuadrotorDynamics()
    omega_hi = dyn.wrench_to_rotor_speeds(500.0, np.array([5.0, -5.0, 2.0]))
    assert np.all(omega_hi <= dyn.params.omega_max + 1e-9)
    assert np.all(omega_hi >= dyn.params.omega_min - 1e-9)

    omega_lo = dyn.wrench_to_rotor_speeds(-50.0, np.zeros(3))
    np.testing.assert_allclose(omega_lo, np.full(4, dyn.params.omega_min), atol=1e-9)


def test_so3_operators_and_euler_roundtrip():
    v = np.array([0.3, -0.7, 1.1])
    S = hat(v)
    np.testing.assert_allclose(S + S.T, np.zeros((3, 3)), atol=1e-12)
    np.testing.assert_allclose(vee(S), v, atol=1e-12)

    eul = np.array([0.22, -0.31, 0.85])
    R = euler_to_rotmat(*eul)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)
    np.testing.assert_allclose(rotmat_to_euler(R), eul, atol=1e-10)

    # Identity quaternion -> identity rotation
    np.testing.assert_allclose(quat_xyzw_to_rotmat(np.array([0.0, 0.0, 0.0, 1.0])), np.eye(3), atol=1e-12)


def test_hover_equilibrium_and_linearized_dare():
    params = QuadrotorParams()
    dyn = QuadrotorDynamics(params)
    f_hover = params.total_mass * params.gravity
    omega_hover = dyn.wrench_to_rotor_speeds(f_hover, np.zeros(3))
    dp, dv, dR, domega = dyn.state_derivatives(
        pos=np.array([0.0, 0.0, 2.0]),
        vel=np.zeros(3),
        R=np.eye(3),
        omega_body=np.zeros(3),
        rotor_speeds=omega_hover,
    )
    np.testing.assert_allclose(dp, np.zeros(3), atol=1e-10)
    np.testing.assert_allclose(dv, np.zeros(3), atol=1e-10)
    np.testing.assert_allclose(dR, np.zeros((3, 3)), atol=1e-10)
    np.testing.assert_allclose(domega, np.zeros(3), atol=1e-10)

    A_d, B_d = dyn.linearized_hover_matrices(dt=1.0 / 240.0)
    P = solve_discrete_are(A_d, B_d, np.eye(12), np.eye(4))
    assert P.shape == (12, 12)
    assert np.all(np.linalg.eigvalsh(P) > 0.0)
