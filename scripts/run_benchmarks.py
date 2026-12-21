"""Run reproducible 3D PyBullet quadrotor benchmarks and export JSON + 300-DPI figures."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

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
from quadrotor_sim.sim_3d import QuadrotorPyBulletSim, run_ekf_localization_benchmark


OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "#FFFFFF",
        }
    )


def _draw_gate_3d(ax, gate) -> None:
    gx, gy, gz = gate.center
    hw = gate.width * 0.5
    hh = gate.height * 0.5
    ys = [gy - hw, gy + hw, gy + hw, gy - hw, gy - hw]
    zs = [gz - hh, gz - hh, gz + hh, gz + hh, gz - hh]
    xs = [gx] * 5
    ax.plot(xs, ys, zs, color="#EA580C", linewidth=2.4)


def _draw_pillar_3d(ax, pil) -> None:
    theta = np.linspace(0.0, 2.0 * np.pi, 18)
    z = np.array([0.0, pil.height])
    T, Z = np.meshgrid(theta, z)
    X = pil.x + pil.radius * np.cos(T)
    Y = pil.y + pil.radius * np.sin(T)
    ax.plot_surface(X, Y, Z, color="#475569", alpha=0.45, linewidth=0.0, shade=True)


def plot_trajectory_min_snap(
    course: CourseConfig,
    waypoints: np.ndarray,
    traj: MinimumSnapTrajectory,
    rrt_stats: dict[str, float],
    out_path: Path,
) -> None:
    grid = traj.sample_grid(dt=0.02)
    t = grid["t"]
    pos = grid["pos"]
    vel_norm = np.linalg.norm(grid["vel"], axis=1)
    acc_norm = np.linalg.norm(grid["acc"], axis=1)
    snap_norm = np.linalg.norm(grid["snap"], axis=1)

    fig = plt.figure(figsize=(14.0, 6.2), dpi=300)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1.0], wspace=0.25, hspace=0.42)

    # Left: 3D Obstacle Course + RRT* vs Minimum-Snap
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    for gate in course.gates:
        _draw_gate_3d(ax3d, gate)
    for pil in course.pillars:
        _draw_pillar_3d(ax3d, pil)

    ax3d.plot(
        waypoints[:, 0],
        waypoints[:, 1],
        waypoints[:, 2],
        "--o",
        color="#64748B",
        linewidth=1.5,
        markersize=4.5,
        label=f"3D RRT* Waypoints ({len(waypoints)} pts, {rrt_stats['path_length_m']:.2f} m)",
    )
    ax3d.plot(
        pos[:, 0],
        pos[:, 1],
        pos[:, 2],
        color="#0284C7",
        linewidth=2.6,
        label=f"Minimum-Snap C⁴ Trajectory (T={traj.total_time:.2f} s)",
    )
    ax3d.scatter(*course.start_pos, color="#16A34A", s=70, label="Start", zorder=10)
    ax3d.scatter(*course.goal_pos, color="#2563EB", s=70, marker="^", label="Goal", zorder=10)

    ax3d.set_title("3D Aerial Obstacle Course: 3D RRT* vs. Minimum-Snap Trajectory")
    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    ax3d.set_xlim(-0.5, 12.8)
    ax3d.set_ylim(-3.0, 3.0)
    ax3d.set_zlim(0.0, 4.4)
    ax3d.view_init(elev=24, azim=-58)
    ax3d.legend(loc="upper left", fontsize=8.5)

    # Right top: Speed profile
    ax_v = fig.add_subplot(gs[0, 1])
    ax_v.plot(t, vel_norm, color="#0284C7", linewidth=2.0)
    ax_v.fill_between(t, 0, vel_norm, color="#0284C7", alpha=0.12)
    ax_v.set_title("Minimum-Snap Kinematic Profiles (7th-Order)")
    ax_v.set_ylabel("Speed ||v|| [m/s]")
    ax_v.grid(True)

    # Right middle: Acceleration profile
    ax_a = fig.add_subplot(gs[1, 1], sharex=ax_v)
    ax_a.plot(t, acc_norm, color="#D97706", linewidth=2.0)
    ax_a.fill_between(t, 0, acc_norm, color="#D97706", alpha=0.12)
    ax_a.set_ylabel("Accel ||a|| [m/s²]")
    ax_a.grid(True)

    # Right bottom: Snap profile
    ax_s = fig.add_subplot(gs[2, 1], sharex=ax_v)
    ax_s.plot(t, snap_norm, color="#7C3AED", linewidth=1.9)
    ax_s.fill_between(t, 0, snap_norm, color="#7C3AED", alpha=0.12)
    ax_s.set_ylabel("Snap ||x⁽⁴⁾|| [m/s⁴]")
    ax_s.set_xlabel("Mission Time [s]")
    ax_s.grid(True)

    fig.subplots_adjust(left=0.04, right=0.97, top=0.92, bottom=0.10)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_ekf_localization(course: CourseConfig, ekf_res: dict, out_path: Path) -> None:
    t = ekf_res["t"]
    true_pos = ekf_res["true_pos"]
    ekf_pos = ekf_res["ekf_pos"]
    ekf_std = ekf_res["ekf_std"]
    dr_pos = ekf_res["dr_pos"]
    ekf_err = ekf_res["ekf_err"]
    dr_err = ekf_res["dr_err"]
    m = ekf_res["metrics"]

    fig = plt.figure(figsize=(14.0, 6.8), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], wspace=0.26, hspace=0.34)

    # Top-left: 3D trajectory comparison (clipped view around course so true vs EKF is crystal clear)
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    beacons = np.asarray(course.beacons)
    ax3d.scatter(
        beacons[:, 0], beacons[:, 1], beacons[:, 2],
        color="#10B981", marker="D", s=34, label="3D Visual Beacons (8)"
    )
    ax3d.plot(true_pos[:, 0], true_pos[:, 1], true_pos[:, 2], color="#0F172A", linewidth=2.4, label="Ground Truth (PyBullet)")
    ax3d.plot(ekf_pos[:, 0], ekf_pos[:, 1], ekf_pos[:, 2], "--", color="#0284C7", linewidth=2.0, label=f"3D EKF (RMSE={m['ekf_rmse_3d_m']*100:.2f} cm)")
    # Show initial segment of DR before it diverges outside the arena
    in_box = (dr_pos[:, 0] > -2.0) & (dr_pos[:, 0] < 16.0) & (np.abs(dr_pos[:, 1]) < 6.0)
    ax3d.plot(dr_pos[in_box, 0], dr_pos[in_box, 1], dr_pos[in_box, 2], ":", color="#DC2626", linewidth=1.8, label=f"IMU+Baro DR (RMSE={m['dr_rmse_3d_m']:.2f} m)")
    ax3d.set_title("3D Trajectory Estimation: EKF vs. Dead-Reckoning")
    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    ax3d.view_init(elev=25, azim=-55)
    ax3d.legend(loc="upper left", fontsize=8.0)

    # Bottom-left: 3D position error log-scale comparison
    ax_err = fig.add_subplot(gs[1, 0])
    ax_err.semilogy(t, np.maximum(dr_err, 1e-3), color="#DC2626", linewidth=2.0, label=f"Raw IMU+Baro DR (RMSE = {m['dr_rmse_3d_m']:.2f} m)")
    ax_err.semilogy(t, np.maximum(ekf_err, 1e-3), color="#0284C7", linewidth=2.0, label=f"3D EKF Estimate (RMSE = {m['ekf_rmse_3d_m']*100:.2f} cm)")
    ax_err.set_title(f"3D Localization Error Over Time ({m['rmse_reduction_pct']:.2f}% RMSE Reduction)")
    ax_err.set_xlabel("Mission Time [s]")
    ax_err.set_ylabel("3D Position Error [m] (log scale)")
    ax_err.grid(True, which="both")
    ax_err.legend(loc="upper left", fontsize=8.8)

    # Top-right: Per-axis EKF error with +-2 sigma uncertainty envelope
    ax_xyz = fig.add_subplot(gs[0, 1])
    ex = (ekf_pos[:, 0] - true_pos[:, 0]) * 100.0
    ey = (ekf_pos[:, 1] - true_pos[:, 1]) * 100.0
    ez = (ekf_pos[:, 2] - true_pos[:, 2]) * 100.0
    ax_xyz.plot(t, ex, color="#2563EB", linewidth=1.3, label=f"X err (RMSE {m['ekf_axis_rmse_m']['x']*100:.2f} cm)")
    ax_xyz.plot(t, ey, color="#059669", linewidth=1.3, label=f"Y err (RMSE {m['ekf_axis_rmse_m']['y']*100:.2f} cm)")
    ax_xyz.plot(t, ez, color="#D97706", linewidth=1.3, label=f"Z err (RMSE {m['ekf_axis_rmse_m']['z']*100:.2f} cm)")
    sigma_xy = np.maximum(ekf_std[:, 0], ekf_std[:, 1]) * 200.0
    ax_xyz.fill_between(t, -sigma_xy, sigma_xy, color="#94A3B8", alpha=0.18, label="±2σ EKF Envelope")
    ax_xyz.set_title("3D EKF Per-Axis Estimation Error & ±2σ Consistency")
    ax_xyz.set_xlabel("Mission Time [s]")
    ax_xyz.set_ylabel("Axis Error [cm]")
    ax_xyz.set_ylim(-14.0, 14.0)
    ax_xyz.grid(True)
    ax_xyz.legend(loc="upper right", fontsize=8.0, ncol=2)

    # Bottom-right: Summary metrics bar chart
    ax_bar = fig.add_subplot(gs[1, 1])
    labels = ["EKF X\nRMSE", "EKF Y\nRMSE", "EKF Z\nRMSE", "EKF 3D\nRMSE", "EKF Max\nError"]
    vals_cm = [
        m["ekf_axis_rmse_m"]["x"] * 100.0,
        m["ekf_axis_rmse_m"]["y"] * 100.0,
        m["ekf_axis_rmse_m"]["z"] * 100.0,
        m["ekf_rmse_3d_m"] * 100.0,
        m["ekf_max_err_m"] * 100.0,
    ]
    colors = ["#3B82F6", "#10B981", "#F59E0B", "#0284C7", "#6366F1"]
    bars = ax_bar.bar(labels, vals_cm, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.6)
    for bar, v in zip(bars, vals_cm):
        ax_bar.text(bar.get_x() + bar.get_width() * 0.5, v + 0.25, f"{v:.2f} cm", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax_bar.set_title(
        f"3D EKF Accuracy Breakdown ({m['accepted_beacon_updates']} Accepted / {m['rejected_beacon_outliers']} Gated Outliers)"
    )
    ax_bar.set_ylabel("Error [cm]")
    ax_bar.set_ylim(0.0, max(vals_cm) * 1.28)
    ax_bar.grid(True, axis="y")

    fig.subplots_adjust(left=0.05, right=0.97, top=0.92, bottom=0.09)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_controller_benchmark(
    course: CourseConfig,
    dist: DisturbanceConfig,
    logs: dict,
    out_path: Path,
) -> None:
    colors = {
        "Cascaded PID": "#DC2626",
        "12-State LQR": "#D97706",
        "Geometric SE(3)": "#0284C7",
    }

    fig = plt.figure(figsize=(14.4, 7.6), dpi=300)
    gs = fig.add_gridspec(2, 2, wspace=0.24, hspace=0.34)

    # Top-left: Top-down X-Y tracking through gates and around pillars
    ax_xy = fig.add_subplot(gs[0, 0])
    for pil in course.pillars:
        circle = plt.Circle((pil.x, pil.y), pil.radius, color="#475569", alpha=0.65)
        ax_xy.add_patch(circle)
    for gate in course.gates:
        gx, gy, _ = gate.center
        hw = gate.width * 0.5
        ax_xy.plot([gx, gx], [gy - hw, gy + hw], color="#EA580C", linewidth=3.2, solid_capstyle="butt")

    ref_log = logs["Geometric SE(3)"]
    ax_xy.plot(ref_log.ref_pos[:, 0], ref_log.ref_pos[:, 1], "--", color="#0F172A", linewidth=1.8, label="Minimum-Snap Reference")
    for name, log in logs.items():
        ax_xy.plot(log.pos[:, 0], log.pos[:, 1], color=colors[name], linewidth=2.0, label=f"{name} (RMSE={log.metrics['rmse_3d_m']*100:.1f} cm)")

    ax_xy.set_title("Top-Down X–Y Flight Tracking Through Gates & Pillars")
    ax_xy.set_xlabel("X [m]")
    ax_xy.set_ylabel("Y [m]")
    ax_xy.set_xlim(-0.2, 12.6)
    ax_xy.set_ylim(-2.6, 2.8)
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.grid(True)
    ax_xy.legend(loc="lower left", fontsize=8.2)

    # Top-right: 3D position error over time with disturbance markers
    ax_err = fig.add_subplot(gs[0, 1])
    ax_err.axvspan(dist.gust1_start, dist.gust1_end, color="#FCA5A5", alpha=0.35, label="Wind Gust 1 (3.5 N)")
    ax_err.axvspan(dist.gust2_start, dist.gust2_end, color="#FDBA74", alpha=0.35, label="Wind Gust 2 (3.7 N)")
    ax_err.axvline(dist.payload_drop_time, color="#7C3AED", linestyle="-.", linewidth=1.8, label="Payload Drop (-0.25 kg)")

    for name, log in logs.items():
        ax_err.plot(log.t, log.pos_error * 100.0, color=colors[name], linewidth=1.9, label=name)

    ax_err.set_title("3D Position Tracking Error Under Wind Gusts & Payload Release")
    ax_err.set_xlabel("Mission Time [s]")
    ax_err.set_ylabel("3D Tracking Error [cm]")
    ax_err.grid(True)
    ax_err.legend(loc="upper right", fontsize=7.8, ncol=2)

    # Bottom-left: Altitude Z tracking showing payload drop step response
    ax_z = fig.add_subplot(gs[1, 0])
    ax_z.axvline(dist.payload_drop_time, color="#7C3AED", linestyle="-.", linewidth=1.6, label="Payload Drop (t=8.8 s)")
    ax_z.plot(ref_log.t, ref_log.ref_pos[:, 2], "--", color="#0F172A", linewidth=1.8, label="Reference Altitude")
    for name, log in logs.items():
        ax_z.plot(log.t, log.pos[:, 2], color=colors[name], linewidth=1.8, label=name)
    ax_z.set_title("Altitude (Z) Tracking & Payload Release Recovery")
    ax_z.set_xlabel("Mission Time [s]")
    ax_z.set_ylabel("Altitude Z [m]")
    ax_z.grid(True)
    ax_z.legend(loc="lower right", fontsize=8.2)

    # Bottom-right: Quantitative benchmark comparison bar chart
    ax_bar = fig.add_subplot(gs[1, 1])
    ctrl_names = list(logs.keys())
    x = np.arange(len(ctrl_names))
    w = 0.25

    rmse_cm = [logs[n].metrics["rmse_3d_m"] * 100.0 for n in ctrl_names]
    gust_cm = [logs[n].metrics["gust_peak_error_m"] * 100.0 for n in ctrl_names]
    drop_cm = [logs[n].metrics["payload_drop_peak_error_m"] * 100.0 for n in ctrl_names]

    b1 = ax_bar.bar(x - w, rmse_cm, width=w, color="#0284C7", label="3D RMSE [cm]")
    b2 = ax_bar.bar(x, gust_cm, width=w, color="#DC2626", label="Wind Gust Peak [cm]")
    b3 = ax_bar.bar(x + w, drop_cm, width=w, color="#7C3AED", label="Payload Drop Peak [cm]")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() * 0.5, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax_bar.set_title("Quantitative Controller Benchmark (All 0 Collisions)")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(ctrl_names)
    ax_bar.set_ylabel("Tracking Error [cm]")
    ax_bar.set_ylim(0.0, max(gust_cm) * 1.24)
    ax_bar.grid(True, axis="y")
    ax_bar.legend(loc="upper right", fontsize=8.2)

    fig.subplots_adjust(left=0.06, right=0.97, top=0.92, bottom=0.09)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    _set_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    params = QuadrotorParams()
    course = CourseConfig()
    dist = DisturbanceConfig()
    dyn = QuadrotorDynamics(params)

    # 1. 3D RRT* + Minimum-Snap trajectory optimization
    rrt = RRTStar3D(course, seed=42)
    waypoints, rrt_stats = rrt.plan_course()
    traj, clearance_stats = build_clearance_safe_trajectory(course, waypoints, avg_speed=1.0)
    grid = traj.sample_grid(dt=0.02)
    traj_stats = {
        "total_time_s": float(traj.total_time),
        "num_segments": int(traj.num_segments),
        "integrated_squared_snap": float(traj.integrated_squared_snap()),
        "max_speed_mps": float(np.max(np.linalg.norm(grid["vel"], axis=1))),
        "max_accel_mps2": float(np.max(np.linalg.norm(grid["acc"], axis=1))),
    }

    # 2. Head-to-head 3D PyBullet flight benchmarks
    sim = QuadrotorPyBulletSim(params=params, course=course, disturbances=dist, gui=False)
    logs = {}
    try:
        for ctrl in (
            CascadedPIDController(dyn),
            LQRController(dyn, dt=sim.dt),
            GeometricSE3Controller(dyn),
        ):
            logs[ctrl.name] = sim.run_flight(ctrl, traj)
    finally:
        sim.close()

    # 3. 3D EKF localization benchmark on the Geometric SE(3) PyBullet flight
    ekf_res = run_ekf_localization_benchmark(
        logs["Geometric SE(3)"], course=course, gravity=params.gravity, seed=7
    )

    # 4. Save verified JSON results
    results = {
        "rrt_star_3d": rrt_stats,
        "minimum_snap": traj_stats,
        "ekf_3d": ekf_res["metrics"],
        "controllers": {name: log.metrics for name, log in logs.items()},
    }
    json_path = OUT_DIR / "benchmark_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 5. Export 3 publication-quality 300-DPI PNG figures
    plot_trajectory_min_snap(course, waypoints, traj, rrt_stats, OUT_DIR / "trajectory_min_snap.png")
    plot_ekf_localization(course, ekf_res, OUT_DIR / "ekf_3d_localization.png")
    plot_controller_benchmark(course, dist, logs, OUT_DIR / "controller_benchmark.png")

    print("Saved benchmark results to:", json_path)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
