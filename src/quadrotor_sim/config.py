"""Configuration dataclasses for the 6-DOF quadrotor, 3D aerial course, and disturbances."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class QuadrotorParams:
    """Physical parameters for an X-configuration 6-DOF quadrotor."""

    base_mass: float = 1.25          # kg (frame + battery + avionics + motors)
    payload_mass: float = 0.25       # kg (detachable bottom cargo mass)
    gravity: float = 9.81            # m/s^2
    arm_length: float = 0.22         # m (center to rotor hub)
    ixx: float = 0.0145              # kg*m^2
    iyy: float = 0.0145              # kg*m^2
    izz: float = 0.0265              # kg*m^2
    kf: float = 1.20e-5              # N / (rad/s)^2 thrust coefficient
    km: float = 2.40e-7              # N*m / (rad/s)^2 drag torque coefficient
    omega_min: float = 100.0         # rad/s minimum rotor speed
    omega_max: float = 950.0         # rad/s maximum rotor speed
    drag_xyz: tuple[float, float, float] = (0.18, 0.18, 0.25)  # N*s/m linear drag
    collision_radius: float = 0.34   # m horizontal clearance radius

    @property
    def total_mass(self) -> float:
        return self.base_mass + self.payload_mass

    @property
    def inertia_matrix(self) -> np.ndarray:
        return np.diag([self.ixx, self.iyy, self.izz])

    @property
    def drag_matrix(self) -> np.ndarray:
        return np.diag(self.drag_xyz)

    @property
    def arm_offset(self) -> float:
        """X-configuration x/y moment arm d = L / sqrt(2)."""
        return self.arm_length / np.sqrt(2.0)

    @property
    def max_thrust(self) -> float:
        return 4.0 * self.kf * (self.omega_max ** 2)


@dataclass(frozen=True)
class GateSpec:
    """Rectangular 3D aerial gate oriented perpendicular to the X-axis."""

    name: str
    center: tuple[float, float, float]
    width: float = 1.55
    height: float = 1.35
    frame_thickness: float = 0.10


@dataclass(frozen=True)
class PillarSpec:
    """Vertical cylindrical obstacle pillar on the arena floor."""

    name: str
    x: float
    y: float
    radius: float
    height: float


@dataclass(frozen=True)
class DisturbanceConfig:
    """Deterministic 3D wind gusts and mid-flight payload release schedule."""

    # Gust 1: lateral + vertical crosswind + turbulence torque
    gust1_start: float = 4.6
    gust1_end: float = 5.8
    gust1_force: tuple[float, float, float] = (-1.4, 3.2, -0.6)
    gust1_torque: tuple[float, float, float] = (0.045, -0.035, 0.015)

    # Mid-flight payload release
    payload_drop_time: float = 8.8

    # Gust 2: reverse lateral + updraft wind gust after payload release
    gust2_start: float = 11.2
    gust2_end: float = 12.4
    gust2_force: tuple[float, float, float] = (1.2, -3.4, 0.85)
    gust2_torque: tuple[float, float, float] = (-0.045, 0.040, -0.015)

    def wind_wrench(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return smooth raised-cosine 3D wind force (world) and torque (body) at time t."""
        force = np.zeros(3, dtype=float)
        torque = np.zeros(3, dtype=float)

        if self.gust1_start <= t <= self.gust1_end:
            s = (t - self.gust1_start) / (self.gust1_end - self.gust1_start)
            env = 0.5 * (1.0 - np.cos(2.0 * np.pi * s))
            force += env * np.array(self.gust1_force, dtype=float)
            torque += env * np.array(self.gust1_torque, dtype=float)

        if self.gust2_start <= t <= self.gust2_end:
            s = (t - self.gust2_start) / (self.gust2_end - self.gust2_start)
            env = 0.5 * (1.0 - np.cos(2.0 * np.pi * s))
            force += env * np.array(self.gust2_force, dtype=float)
            torque += env * np.array(self.gust2_torque, dtype=float)

        return force, torque


@dataclass(frozen=True)
class CourseConfig:
    """3D aerial obstacle course with gates, vertical pillars, and visual beacons."""

    bounds_min: tuple[float, float, float] = (-1.0, -4.2, 0.35)
    bounds_max: tuple[float, float, float] = (13.2, 4.2, 4.8)
    start_pos: tuple[float, float, float] = (0.4, 0.0, 1.3)
    goal_pos: tuple[float, float, float] = (12.2, 0.0, 1.6)
    gates: tuple[GateSpec, ...] = field(
        default_factory=lambda: (
            GateSpec("Gate-1", (2.8, 0.9, 1.85)),
            GateSpec("Gate-2", (5.8, -1.25, 2.35)),
            GateSpec("Gate-3", (8.7, 1.20, 2.60)),
            GateSpec("Gate-4", (11.1, -0.35, 1.90)),
        )
    )
    pillars: tuple[PillarSpec, ...] = field(
        default_factory=lambda: (
            PillarSpec("Pillar-1", 1.55, 1.70, 0.30, 4.2),
            PillarSpec("Pillar-2", 4.75, -0.10, 0.36, 4.4),
            PillarSpec("Pillar-3", 7.70, -0.20, 0.36, 4.4),
            PillarSpec("Pillar-4", 9.95, 1.15, 0.33, 4.2),
            PillarSpec("Pillar-5", 4.30, 2.05, 0.30, 4.0),
        )
    )
    beacons: tuple[tuple[float, float, float], ...] = field(
        default_factory=lambda: (
            (0.2, -2.5, 0.8),
            (2.8, 2.6, 1.2),
            (4.5, -2.8, 1.0),
            (6.0, 2.4, 1.5),
            (7.8, -2.6, 1.2),
            (9.2, 2.7, 1.4),
            (11.4, -2.4, 1.0),
            (12.4, 2.2, 1.3),
        )
    )
    segment_durations: tuple[float, ...] = (3.0, 3.3, 3.3, 3.2, 2.8)
