"""Continuous Minimum-Snap spline and PyBullet flight clearance from pillars and gate frames."""

import numpy as np
import pybullet as p

from quadrotor_sim.config import CourseConfig, DisturbanceConfig, QuadrotorParams
from quadrotor_sim.controllers import CascadedPIDController, GeometricSE3Controller, LQRController
from quadrotor_sim.dynamics import QuadrotorDynamics
from quadrotor_sim.sim_3d import QuadrotorPyBulletSim
from quadrotor_sim.trajectory import (
    RRTStar3D,
    build_clearance_safe_trajectory,
    trajectory_clearance_profile,
)

MIN_PILLAR_GAP_M = 0.20  # free gap between drone outer radius and nearest pillar surface


def _safe_traj(course):
    waypoints, _ = RRTStar3D(course, seed=42).plan_course()
    traj, _ = build_clearance_safe_trajectory(course, waypoints, avg_speed=1.0)
    return traj


def test_continuous_min_snap_clears_pillars_and_gate_frames():
    course = CourseConfig()
    outer = QuadrotorParams().collision_radius
    traj = _safe_traj(course)
    grid = traj.sample_grid(dt=0.02)
    prof = trajectory_clearance_profile(grid["pos"], course, outer)

    # Every pillar: centre-to-axis distance exceeds pillar radius + drone outer radius
    # with more than 0.20 m of free gap, at every 0.02 s sample.
    assert float(np.min(prof["pillar_gap"])) > MIN_PILLAR_GAP_M
    for pil in course.pillars:
        d = np.hypot(grid["pos"][:, 0] - pil.x, grid["pos"][:, 1] - pil.y)
        assert float(np.min(d)) > pil.radius + outer + MIN_PILLAR_GAP_M

    # Gate frames and legs: strictly positive clearance of the drone envelope.
    assert float(np.min(prof["gate_gap"])) > 0.0

    # Passes through the centre of every gate opening exactly once.
    for gate in course.gates:
        gx = gate.center[0]
        crossings = np.where(np.diff(np.sign(grid["pos"][:, 0] - gx)))[0]
        assert len(crossings) == 1
        q = grid["pos"][crossings[0]]
        assert abs(q[1] - gate.center[1]) < 0.5 * gate.width - outer
        assert abs(q[2] - gate.center[2]) < 0.5 * gate.height - 0.10


def test_pybullet_obstacles_have_matching_collision_shapes():
    course = CourseConfig()
    sim = QuadrotorPyBulletSim(course=course, gui=False)
    try:
        sim.connect()
        shapes = sim.obstacle_shape_report()
        n_gate_bodies = sum(4 + (2 if g.center[2] - g.height / 2 - g.frame_thickness > 0.05 else 0) for g in course.gates)
        assert len(sim.obstacle_ids) == n_gate_bodies + len(course.pillars)
        assert len(shapes) == len(sim.obstacle_ids)
        cyl = [s for s in shapes if s["type"] == p.GEOM_CYLINDER]
        assert len(cyl) == len(course.pillars)
        radii = sorted(round(s["dimensions"][1], 6) for s in cyl)  # cylinder dims: (length, radius)
        assert radii == sorted(round(pil.radius, 6) for pil in course.pillars)
        for s in shapes:
            if s["type"] == p.GEOM_BOX:
                assert min(s["dimensions"]) > 0.0
    finally:
        sim.close()


def test_pybullet_flights_stay_clear_of_all_pillars():
    params = QuadrotorParams()
    course = CourseConfig()
    dyn = QuadrotorDynamics(params)
    traj = _safe_traj(course)
    sim = QuadrotorPyBulletSim(params=params, course=course, disturbances=DisturbanceConfig(), gui=False)
    try:
        for ctrl in (CascadedPIDController(dyn), LQRController(dyn, dt=sim.dt), GeometricSE3Controller(dyn)):
            log = sim.run_flight(ctrl, traj)
            assert log.collision_steps == 0
            prof = trajectory_clearance_profile(log.pos, course, params.collision_radius)
            assert float(np.min(prof["pillar_gap"])) > MIN_PILLAR_GAP_M
            assert float(np.min(prof["gate_gap"])) > 0.0
    finally:
        sim.close()
