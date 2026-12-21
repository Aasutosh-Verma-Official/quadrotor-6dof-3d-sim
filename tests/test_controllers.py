"""Integration tests for Cascaded PID, 12-State LQR, and Geometric SE(3) in PyBullet 3D physics."""

import numpy as np

from quadrotor_sim.config import CourseConfig, DisturbanceConfig, QuadrotorParams
from quadrotor_sim.controllers import (
    CascadedPIDController,
    GeometricSE3Controller,
    LQRController,
)
from quadrotor_sim.dynamics import QuadrotorDynamics
from quadrotor_sim.sim_3d import QuadrotorPyBulletSim
from quadrotor_sim.trajectory import MinimumSnapTrajectory, RRTStar3D, build_clearance_safe_trajectory


def test_all_three_controllers_fly_course_collision_free_and_se3_wins():
    params = QuadrotorParams()
    course = CourseConfig()
    dist = DisturbanceConfig()
    dyn = QuadrotorDynamics(params)

    waypoints, _ = RRTStar3D(course, seed=42).plan_course()
    traj, _ = build_clearance_safe_trajectory(course, waypoints, avg_speed=1.0)

    sim = QuadrotorPyBulletSim(params=params, course=course, disturbances=dist, gui=False)
    try:
        pid_log = sim.run_flight(CascadedPIDController(dyn), traj)
        lqr_log = sim.run_flight(LQRController(dyn, dt=sim.dt), traj)
        se3_log = sim.run_flight(GeometricSE3Controller(dyn), traj)
    finally:
        sim.close()

    # All three fly the entire 3D obstacle course with zero collisions
    assert pid_log.collision_steps == 0
    assert lqr_log.collision_steps == 0
    assert se3_log.collision_steps == 0

    # All three track stably under wind gusts + mid-flight payload drop
    assert pid_log.metrics["rmse_3d_m"] < 0.25
    assert lqr_log.metrics["rmse_3d_m"] < 0.15
    assert se3_log.metrics["rmse_3d_m"] < 0.10

    # Geometric SE(3) achieves the lowest 3D RMSE and smallest wind-gust excursion
    assert se3_log.metrics["rmse_3d_m"] < lqr_log.metrics["rmse_3d_m"] < pid_log.metrics["rmse_3d_m"]
    assert se3_log.metrics["gust_peak_error_m"] < pid_log.metrics["gust_peak_error_m"]
