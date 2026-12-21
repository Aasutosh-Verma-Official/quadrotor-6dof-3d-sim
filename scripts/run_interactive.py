"""Interactive 3D PyBullet GUI launcher for the 6-DOF Autonomous Quadrotor Simulator."""

from __future__ import annotations

import argparse
from quadrotor_sim import (
    CascadedPIDController,
    CourseConfig,
    DisturbanceConfig,
    GeometricSE3Controller,
    LQRController,
    MinimumSnapTrajectory,
    QuadrotorDynamics,
    QuadrotorParams,
    RRTStar3D,
)
from quadrotor_sim.trajectory import build_clearance_safe_trajectory
from quadrotor_sim.sim_3d import QuadrotorPyBulletSim


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 6-DOF Autonomous Quadrotor 3D PyBullet simulator."
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open interactive PyBullet 3D OpenGL window (headless DIRECT mode if omitted).",
    )
    parser.add_argument(
        "--controller",
        choices=["se3", "lqr", "pid"],
        default="se3",
        help="Flight controller to run: se3 (Geometric SE(3)), lqr (12-State LQR), or pid (Cascaded PID).",
    )
    parser.add_argument(
        "--avg-speed",
        type=float,
        default=1.0,
        help="Average minimum-snap cruise speed in m/s (default: 1.0).",
    )
    args = parser.parse_args()

    params = QuadrotorParams()
    course = CourseConfig()
    dist = DisturbanceConfig()
    dyn = QuadrotorDynamics(params)

    waypoints, rrt_stats = RRTStar3D(course, seed=42).plan_course()
    traj, _ = build_clearance_safe_trajectory(course, waypoints, avg_speed=args.avg_speed)

    sim = QuadrotorPyBulletSim(params=params, course=course, disturbances=dist, gui=args.gui)
    ctrl_map = {
        "pid": CascadedPIDController(dyn),
        "lqr": LQRController(dyn, dt=sim.dt),
        "se3": GeometricSE3Controller(dyn),
    }
    ctrl = ctrl_map[args.controller]

    print(
        f"Planned {rrt_stats['num_waypoints']} 3D RRT* waypoints "
        f"({rrt_stats['path_length_m']:.2f} m) -> Minimum-Snap T={traj.total_time:.2f} s"
    )
    print(f"Flying with {ctrl.name} ({'GUI' if args.gui else 'DIRECT'} mode)...")
    try:
        log = sim.run_flight(ctrl, traj, realtime_gui=args.gui)
    finally:
        sim.close()

    print("Flight complete! Metrics:")
    for k, v in log.metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
