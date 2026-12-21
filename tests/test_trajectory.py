"""Unit tests for 3D RRT* obstacle avoidance and 3D Minimum-Snap trajectory optimization."""

import numpy as np

from quadrotor_sim.config import CourseConfig
from quadrotor_sim.trajectory import (
    MinimumSnapTrajectory,
    RRTStar3D,
    is_segment_collision_free,
)


def test_rrt_star_3d_collision_free_and_passes_gates():
    course = CourseConfig()
    planner = RRTStar3D(course, seed=42)
    waypoints, stats = planner.plan_course()

    assert len(waypoints) >= len(course.gates) + 2
    assert stats["path_length_m"] > 10.0

    # Start and goal match exactly
    np.testing.assert_allclose(waypoints[0], course.start_pos, atol=1e-9)
    np.testing.assert_allclose(waypoints[-1], course.goal_pos, atol=1e-9)

    # Every gate center is visited
    for gate in course.gates:
        dists = np.linalg.norm(waypoints - np.asarray(gate.center), axis=1)
        assert float(np.min(dists)) < 1e-6

    # Every segment is strictly collision-free
    for i in range(len(waypoints) - 1):
        assert is_segment_collision_free(waypoints[i], waypoints[i + 1], course, margin=0.36)


def test_minimum_snap_boundary_and_c4_continuity():
    waypoints = np.array(
        [
            [0.0, 0.0, 1.0],
            [2.5, 1.0, 1.8],
            [5.5, -1.2, 2.2],
            [8.5, 0.8, 1.6],
        ]
    )
    durations = np.array([2.5, 3.0, 2.8])
    traj = MinimumSnapTrajectory(waypoints, segment_durations=durations)

    # Exact waypoint passage
    for idx, t_wp in enumerate(traj.cum_times):
        s = traj.sample(float(t_wp))
        np.testing.assert_allclose(s.pos, waypoints[idx], atol=1e-6)

    # Zero velocity, acceleration, jerk at start and end
    s0 = traj.sample(0.0)
    sf = traj.sample(traj.total_time)
    np.testing.assert_allclose(s0.vel, np.zeros(3), atol=1e-6)
    np.testing.assert_allclose(s0.acc, np.zeros(3), atol=1e-6)
    np.testing.assert_allclose(s0.jerk, np.zeros(3), atol=1e-5)
    np.testing.assert_allclose(sf.vel, np.zeros(3), atol=1e-6)
    np.testing.assert_allclose(sf.acc, np.zeros(3), atol=1e-6)
    np.testing.assert_allclose(sf.jerk, np.zeros(3), atol=1e-5)

    # C^4 continuity across every interior knot (position, vel, acc, jerk, snap)
    eps = 1e-7
    for t_knot in traj.cum_times[1:-1]:
        left = traj.sample(float(t_knot) - eps)
        right = traj.sample(float(t_knot) + eps)
        np.testing.assert_allclose(left.pos, right.pos, atol=1e-4)
        np.testing.assert_allclose(left.vel, right.vel, atol=1e-4)
        np.testing.assert_allclose(left.acc, right.acc, atol=1e-3)
        np.testing.assert_allclose(left.jerk, right.jerk, atol=1e-2)
        np.testing.assert_allclose(left.snap, right.snap, atol=1e-2)

    assert traj.integrated_squared_snap() > 0.0
