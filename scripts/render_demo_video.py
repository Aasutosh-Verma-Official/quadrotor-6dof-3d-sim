"""Render a crisp 720p MP4 demo video of the 3D PyBullet quadrotor + live telemetry side-panel."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from quadrotor_sim import (
    CourseConfig,
    DisturbanceConfig,
    GeometricSE3Controller,
    MinimumSnapTrajectory,
    QuadrotorDynamics,
    QuadrotorParams,
    RRTStar3D,
)
from quadrotor_sim.trajectory import build_clearance_safe_trajectory
from quadrotor_sim.sim_3d import QuadrotorPyBulletSim, run_ekf_localization_benchmark


OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def _render_side_panel(
    width: int,
    height: int,
    course: CourseConfig,
    dist: DisturbanceConfig,
    t_hist: np.ndarray,
    pos_hist: np.ndarray,
    ref_hist: np.ndarray,
    err_hist: np.ndarray,
    ekf_pos_hist: np.ndarray,
    idx: int,
    wind_f: np.ndarray,
    payload_attached: bool,
) -> np.ndarray:
    """Render a clean 512x720 telemetry panel with top-down path, EKF trace, and live 3D error."""
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#0F172A")
    gs = fig.add_gridspec(3, 1, height_ratios=[1.35, 1.0, 0.72], hspace=0.38)

    # Panel 1: Top-down 2D trajectory + gates + pillars + EKF estimate
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#1E293B")
    for pil in course.pillars:
        c = plt.Circle((pil.x, pil.y), pil.radius, color="#94A3B8", alpha=0.8)
        ax1.add_patch(c)
    for gate in course.gates:
        gx, gy, _ = gate.center
        hw = gate.width * 0.5
        ax1.plot([gx, gx], [gy - hw, gy + hw], color="#F97316", linewidth=3.2)

    ax1.plot(ref_hist[:, 0], ref_hist[:, 1], "--", color="#64748B", linewidth=1.3, label="Min-Snap Ref")
    ax1.plot(pos_hist[: idx + 1, 0], pos_hist[: idx + 1, 1], color="#38BDF8", linewidth=2.2, label="True 3D Flight")
    ax1.plot(ekf_pos_hist[: idx + 1, 0], ekf_pos_hist[: idx + 1, 1], ":", color="#34D399", linewidth=1.7, label="3D EKF")
    ax1.scatter(pos_hist[idx, 0], pos_hist[idx, 1], color="#FACC15", s=55, zorder=10)

    ax1.set_xlim(-0.3, 12.7)
    ax1.set_ylim(-2.6, 2.8)
    ax1.set_title("Top-Down Path, Gates & 3D EKF Estimate", color="#F8FAFC", fontsize=10.5, fontweight="bold")
    ax1.tick_params(colors="#CBD5E1", labelsize=8)
    for sp in ax1.spines.values():
        sp.set_color("#334155")
    ax1.grid(True, color="#334155", linestyle="--", linewidth=0.6)
    ax1.legend(loc="lower left", fontsize=7.6, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC")

    # Panel 2: Live 3D tracking error curve
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#1E293B")
    ax2.axvspan(dist.gust1_start, dist.gust1_end, color="#EF4444", alpha=0.22, label="Wind Gust")
    ax2.axvspan(dist.gust2_start, dist.gust2_end, color="#F97316", alpha=0.22)
    ax2.axvline(dist.payload_drop_time, color="#A855F7", linestyle="-.", linewidth=1.4, label="Payload Drop")
    ax2.plot(t_hist[: idx + 1], err_hist[: idx + 1] * 100.0, color="#38BDF8", linewidth=2.0)
    ax2.scatter(t_hist[idx], err_hist[idx] * 100.0, color="#FACC15", s=38, zorder=10)
    ax2.set_xlim(0.0, float(t_hist[-1]))
    ax2.set_ylim(0.0, 28.0)
    ax2.set_title("Geometric SE(3) 3D Tracking Error [cm]", color="#F8FAFC", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Time [s]", color="#CBD5E1", fontsize=8.5)
    ax2.set_ylabel("Error [cm]", color="#CBD5E1", fontsize=8.5, labelpad=7)
    ax2.tick_params(colors="#CBD5E1", labelsize=8)
    for sp in ax2.spines.values():
        sp.set_color("#334155")
    ax2.grid(True, color="#334155", linestyle="--", linewidth=0.6)
    ax2.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC")

    # Panel 3: Live flight status card
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor("#1E293B")
    ax3.set_xticks([])
    ax3.set_yticks([])
    for sp in ax3.spines.values():
        sp.set_color("#334155")

    t_now = float(t_hist[idx])
    p_now = pos_hist[idx]
    err_cm = float(err_hist[idx] * 100.0)
    wind_mag = float(np.linalg.norm(wind_f))
    wind_status = f"ACTIVE ({wind_mag:.1f} N)" if wind_mag > 0.15 else "Calm (0.0 N)"
    wind_col = "#F87171" if wind_mag > 0.15 else "#34D399"
    pay_status = "ATTACHED (1.50 kg)" if payload_attached else "RELEASED (1.25 kg)"
    pay_col = "#FBBF24" if payload_attached else "#C084FC"

    ax3.text(0.05, 0.80, f"Time: {t_now:5.2f} s   |   Controller: Geometric SE(3)", color="#F8FAFC", fontsize=9.2, fontweight="bold", transform=ax3.transAxes)
    ax3.text(0.05, 0.56, f"Pos: ({p_now[0]:5.2f}, {p_now[1]:5.2f}, {p_now[2]:4.2f}) m   |   Err: {err_cm:4.1f} cm", color="#38BDF8", fontsize=9.0, transform=ax3.transAxes)
    ax3.text(0.05, 0.32, f"3D Wind Gust: {wind_status}", color=wind_col, fontsize=9.0, fontweight="bold", transform=ax3.transAxes)
    ax3.text(0.05, 0.10, f"Cargo Payload: {pay_status}", color=pay_col, fontsize=9.0, fontweight="bold", transform=ax3.transAxes)

    fig.subplots_adjust(left=0.17, right=0.95, top=0.94, bottom=0.04)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[:, :, :3].copy()
    plt.close(fig)
    return rgb


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = OUT_DIR / "quadrotor_3d_demo.mp4"

    params = QuadrotorParams()
    course = CourseConfig()
    dist = DisturbanceConfig()
    dyn = QuadrotorDynamics(params)

    waypoints, _ = RRTStar3D(course, seed=42).plan_course()
    traj, _ = build_clearance_safe_trajectory(course, waypoints, avg_speed=1.0)

    # Pre-run once to get full log & 3D EKF history for live side-panel plots
    sim_pre = QuadrotorPyBulletSim(params=params, course=course, disturbances=dist, gui=False)
    try:
        log = sim_pre.run_flight(GeometricSE3Controller(dyn), traj)
    finally:
        sim_pre.close()
    ekf_res = run_ekf_localization_benchmark(log, course=course, gravity=params.gravity, seed=7)
    ekf_pos_hist = ekf_res["ekf_pos"]

    # Render synchronized 30 fps 1280x720 video (240 Hz / 8 = 30 fps)
    cam_w, cam_h = 768, 720
    panel_w, panel_h = 512, 720

    with tempfile.TemporaryDirectory(prefix="quad_frames_") as fdir:
        frames_dir = Path(fdir)
        frame_idx = 0
        sim = QuadrotorPyBulletSim(params=params, course=course, disturbances=dist, gui=False)

        def on_frame(k, t, state, ref, wind_f, payload_attached):
            nonlocal frame_idx
            # Smooth chase camera following the quadrotor through the 3D gates
            cam_target = np.array(
                [
                    state.pos[0] + 0.65,
                    state.pos[1] * 0.65,
                    max(1.25, state.pos[2] - 0.15),
                ]
            )
            yaw_cam = -38.0 + 16.0 * np.sin(0.22 * t)
            rgb_3d = sim.render_camera(
                width=cam_w,
                height=cam_h,
                target=cam_target,
                yaw=float(yaw_cam),
                pitch=-22.0,
                distance=4.1,
            )

            # Subtle HUD banner on 3D view
            img_3d = Image.fromarray(rgb_3d)
            draw = ImageDraw.Draw(img_3d)
            draw.rectangle([0, 0, cam_w, 38], fill=(15, 23, 42))
            draw.text(
                (14, 11),
                "6-DOF Autonomous Quadrotor  |  PyBullet 3D Physics + Minimum-Snap + Geometric SE(3)",
                fill=(248, 250, 252),
            )
            if float(np.linalg.norm(wind_f)) > 0.2:
                draw.rectangle([14, 48, 245, 78], fill=(185, 28, 28))
                draw.text((24, 56), "3D WIND GUST DISTURBANCE", fill=(255, 255, 255))
            if (not payload_attached) and (t < dist.payload_drop_time + 2.2):
                draw.rectangle([14, 84, 245, 114], fill=(126, 34, 206))
                draw.text((24, 92), "PAYLOAD RELEASED (-0.25 kg)", fill=(255, 255, 255))

            panel_rgb = _render_side_panel(
                panel_w,
                panel_h,
                course,
                dist,
                log.t,
                log.pos,
                log.ref_pos,
                log.pos_error,
                ekf_pos_hist,
                k,
                wind_f,
                payload_attached,
            )

            combined = np.concatenate([np.asarray(img_3d), panel_rgb], axis=1)
            Image.fromarray(combined).save(frames_dir / f"frame_{frame_idx:05d}.png")
            frame_idx += 1

        try:
            sim.run_flight(
                GeometricSE3Controller(dyn),
                traj,
                frame_callback=on_frame,
                frame_stride=8,
            )
        finally:
            sim.close()

        # Encode crisp H.264 720p MP4 with ffmpeg
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            "30",
            "-i",
            str(frames_dir / "frame_%05d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    print(f"Rendered {frame_idx} frames ({frame_idx / 30.0:.2f} s) to {mp4_path}")


if __name__ == "__main__":
    main()
