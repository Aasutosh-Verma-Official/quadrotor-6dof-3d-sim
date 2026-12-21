"""Unit tests for the 9-state 3D Extended Kalman Filter."""

import numpy as np

from quadrotor_sim.config import CourseConfig, DisturbanceConfig, QuadrotorParams
from quadrotor_sim.controllers import GeometricSE3Controller
from quadrotor_sim.dynamics import QuadrotorDynamics
from quadrotor_sim.ekf_3d import EKF3D
from quadrotor_sim.sim_3d import QuadrotorPyBulletSim, run_ekf_localization_benchmark
from quadrotor_sim.trajectory import MinimumSnapTrajectory


def test_ekf_outlier_rejection_and_covariance_pd():
    ekf = EKF3D(initial_state=np.array([1.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    ekf.predict(np.array([0.0, 0.0, 9.81]), np.zeros(3), dt=0.01)

    beacon = np.array([4.0, 0.0, 1.5])
    # Valid measurement (true range = 3.0 m, az = 0, el = 0)
    accepted = ekf.update_beacon(beacon, np.array([3.02, 0.01, -0.01]))
    assert accepted is True

    # Corrupted outlier measurement (+4.0 m range jump) must be gated out
    rejected = ekf.update_beacon(beacon, np.array([7.0, 0.0, 0.0]))
    assert rejected is False
    assert ekf.rejected_beacon_updates == 1

    # Covariance stays symmetric positive-definite
    np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(ekf.P) > 0.0)


def test_ekf_3d_reduces_rmse_dramatically_vs_dead_reckoning():
    params = QuadrotorParams()
    course = CourseConfig()
    dyn = QuadrotorDynamics(params)
    waypoints = np.array(
        [
            course.start_pos,
            course.gates[0].center,
            course.gates[1].center,
        ]
    )
    traj = MinimumSnapTrajectory(waypoints, avg_speed=1.2)
    sim = QuadrotorPyBulletSim(
        params=params, course=course, disturbances=DisturbanceConfig(), gui=False
    )
    try:
        log = sim.run_flight(GeometricSE3Controller(dyn), traj)
    finally:
        sim.close()

    res = run_ekf_localization_benchmark(log, course, gravity=params.gravity, seed=11)
    m = res["metrics"]
    assert m["ekf_rmse_3d_m"] < 0.08
    assert m["ekf_rmse_3d_m"] < 0.15 * m["dr_rmse_3d_m"]
    assert m["rmse_reduction_pct"] > 85.0
