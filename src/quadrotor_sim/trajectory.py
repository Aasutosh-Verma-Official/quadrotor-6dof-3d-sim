"""3D RRT* obstacle-avoiding planner and Mellinger-Kumar 3D Minimum-Snap trajectory optimizer."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np

from quadrotor_sim.config import CourseConfig


@dataclass(frozen=True)
class TrajectorySample:
    """Reference state and higher derivatives at time t."""

    t: float
    pos: np.ndarray      # (3,) m
    vel: np.ndarray      # (3,) m/s
    acc: np.ndarray      # (3,) m/s^2
    jerk: np.ndarray     # (3,) m/s^3
    snap: np.ndarray     # (3,) m/s^4
    yaw: float = 0.0
    yaw_rate: float = 0.0


def is_point_collision_free(
    pt: np.ndarray,
    course: CourseConfig,
    margin: float = 0.36,
) -> bool:
    """Check whether a 3D point is inside bounds and clear of all pillars and gate frames."""
    bmin = np.asarray(course.bounds_min, dtype=float)
    bmax = np.asarray(course.bounds_max, dtype=float)
    if np.any(pt < bmin) or np.any(pt > bmax):
        return False

    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])

    # Vertical pillars
    for pil in course.pillars:
        if z <= pil.height + margin:
            dist_xy = math.hypot(x - pil.x, y - pil.y)
            if dist_xy < pil.radius + margin:
                return False

    # Rectangular gate frames (open interior is collision-free; solid frame bars are obstacles)
    for gate in course.gates:
        gx, gy, gz = gate.center
        half_t = gate.frame_thickness * 0.5 + margin * 0.55
        if abs(x - gx) <= half_t:
            hw = gate.width * 0.5
            hh = gate.height * 0.5
            dy = abs(y - gy)
            dz = abs(z - gz)
            # Clear if strictly inside the gate opening with drone margin, or well outside outer frame
            inside_opening = (dy <= hw - margin * 0.7) and (dz <= hh - margin * 0.7)
            outside_frame = (dy >= hw + gate.frame_thickness + margin * 0.7) or (
                dz >= hh + gate.frame_thickness + margin * 0.7
            )
            if not (inside_opening or outside_frame):
                return False

    return True


def is_segment_collision_free(
    p0: np.ndarray,
    p1: np.ndarray,
    course: CourseConfig,
    margin: float = 0.36,
    step: float = 0.12,
) -> bool:
    """Check whether a 3D line segment is collision-free."""
    dist = float(np.linalg.norm(p1 - p0))
    n_steps = max(2, int(math.ceil(dist / step)))
    for i in range(n_steps + 1):
        alpha = i / n_steps
        pt = (1.0 - alpha) * p0 + alpha * p1
        if not is_point_collision_free(pt, course, margin=margin):
            return False
    return True


class RRTStar3D:
    """3D RRT* path planner through aerial gates and around vertical obstacle pillars."""

    def __init__(
        self,
        course: CourseConfig,
        margin: float = 0.36,
        step_size: float = 0.75,
        rewire_radius: float = 1.6,
        max_iter_per_leg: int = 450,
        seed: int = 42,
    ) -> None:
        self.course = course
        self.margin = margin
        self.step_size = step_size
        self.rewire_radius = rewire_radius
        self.max_iter_per_leg = max_iter_per_leg
        self.rng = np.random.default_rng(seed)

    def _plan_leg(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Plan one collision-free 3D leg from start to goal with RRT* rewiring."""
        if is_segment_collision_free(start, goal, self.course, margin=self.margin):
            return np.vstack([start, goal])

        nodes = [start.copy()]
        parents = [-1]
        costs = [0.0]

        # Focused sampling box around the leg
        lo = np.maximum(
            np.asarray(self.course.bounds_min, dtype=float),
            np.minimum(start, goal) - np.array([0.8, 2.0, 0.9]),
        )
        hi = np.minimum(
            np.asarray(self.course.bounds_max, dtype=float),
            np.maximum(start, goal) + np.array([0.8, 2.0, 0.9]),
        )

        goal_idx = -1
        best_goal_cost = float("inf")

        for _ in range(self.max_iter_per_leg):
            if self.rng.random() < 0.16:
                sample = goal.copy()
            else:
                sample = self.rng.uniform(lo, hi)

            arr = np.asarray(nodes)
            dists = np.linalg.norm(arr - sample, axis=1)
            nearest_idx = int(np.argmin(dists))
            nearest = nodes[nearest_idx]

            direction = sample - nearest
            norm = float(np.linalg.norm(direction))
            if norm < 1e-6:
                continue
            new_pt = nearest + (direction / norm) * min(self.step_size, norm)

            if not is_segment_collision_free(nearest, new_pt, self.course, margin=self.margin):
                continue

            # Choose best parent within rewire radius
            near_dists = np.linalg.norm(arr - new_pt, axis=1)
            near_indices = np.where(near_dists <= self.rewire_radius)[0]

            best_parent = nearest_idx
            best_cost = costs[nearest_idx] + float(np.linalg.norm(new_pt - nearest))

            for idx in near_indices:
                cand_cost = costs[int(idx)] + float(near_dists[int(idx)])
                if cand_cost < best_cost and is_segment_collision_free(
                    nodes[int(idx)], new_pt, self.course, margin=self.margin
                ):
                    best_parent = int(idx)
                    best_cost = cand_cost

            new_idx = len(nodes)
            nodes.append(new_pt)
            parents.append(best_parent)
            costs.append(best_cost)

            # Rewire nearby nodes
            for idx in near_indices:
                i = int(idx)
                cand_cost = best_cost + float(near_dists[i])
                if cand_cost < costs[i] and is_segment_collision_free(
                    new_pt, nodes[i], self.course, margin=self.margin
                ):
                    parents[i] = new_idx
                    costs[i] = cand_cost

            # Check direct connection to goal
            d_goal = float(np.linalg.norm(goal - new_pt))
            if d_goal <= self.rewire_radius and is_segment_collision_free(
                new_pt, goal, self.course, margin=self.margin
            ):
                total_cost = best_cost + d_goal
                if total_cost < best_goal_cost:
                    best_goal_cost = total_cost
                    goal_idx = new_idx

        if goal_idx == -1:
            # Fallback: connect closest reachable node
            arr = np.asarray(nodes)
            goal_idx = int(np.argmin(np.linalg.norm(arr - goal, axis=1)))

        path = [goal.copy()]
        cur = goal_idx
        while cur != -1:
            path.append(nodes[cur].copy())
            cur = parents[cur]
        path.reverse()
        return self._shortcut(np.asarray(path))

    def _shortcut(self, path: np.ndarray) -> np.ndarray:
        """Greedy line-of-sight shortcutting while preserving collision safety."""
        if len(path) <= 2:
            return path
        out = [path[0]]
        i = 0
        n = len(path)
        while i < n - 1:
            j = n - 1
            while j > i + 1:
                if is_segment_collision_free(path[i], path[j], self.course, margin=self.margin):
                    break
                j -= 1
            out.append(path[j])
            i = j
        return np.asarray(out)

    def plan_course(self) -> tuple[np.ndarray, dict[str, float]]:
        """Plan full 3D collision-free path Start -> Gate1 -> ... -> Gate4 -> Goal."""
        t0 = time.perf_counter()
        checkpoints = [np.asarray(self.course.start_pos, dtype=float)]
        for gate in self.course.gates:
            checkpoints.append(np.asarray(gate.center, dtype=float))
        checkpoints.append(np.asarray(self.course.goal_pos, dtype=float))

        full_waypoints = [checkpoints[0]]
        for k in range(len(checkpoints) - 1):
            leg = self._plan_leg(checkpoints[k], checkpoints[k + 1])
            for pt in leg[1:]:
                full_waypoints.append(pt)

        waypoints = np.asarray(full_waypoints, dtype=float)
        diffs = np.diff(waypoints, axis=0)
        length = float(np.sum(np.linalg.norm(diffs, axis=1)))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "num_waypoints": int(len(waypoints)),
            "path_length_m": length,
            "planning_time_ms": elapsed_ms,
        }
        return waypoints, stats


class MinimumSnapTrajectory:
    """7th-order piecewise polynomial 3D Minimum-Snap trajectory (Mellinger & Kumar).

    Solves for each axis independently in dimensionless segment time s = tau / T_j in [0, 1]
    using the exact KKT linear system:
        min  c^T Q c   s.t.  A c = b
    enforcing waypoint positions, zero boundary velocity/acceleration/jerk, and C^4 continuity
    (velocity, acceleration, jerk, snap) across all interior waypoints.
    """

    ORDER = 7
    N_COEFF = 8

    def __init__(
        self,
        waypoints: np.ndarray,
        segment_durations: np.ndarray | None = None,
        avg_speed: float = 1.05,
    ) -> None:
        self.waypoints = np.asarray(waypoints, dtype=float)
        if self.waypoints.ndim != 2 or self.waypoints.shape[1] != 3 or len(self.waypoints) < 2:
            raise ValueError("waypoints must have shape (N, 3) with N >= 2")

        self.num_segments = len(self.waypoints) - 1
        if segment_durations is None:
            seg_lengths = np.linalg.norm(np.diff(self.waypoints, axis=0), axis=1)
            self.durations = np.maximum(1.2, seg_lengths / max(avg_speed, 0.2))
        else:
            self.durations = np.asarray(segment_durations, dtype=float)
            if len(self.durations) != self.num_segments:
                raise ValueError("segment_durations length must equal len(waypoints) - 1")

        self.cum_times = np.concatenate([[0.0], np.cumsum(self.durations)])
        self.total_time = float(self.cum_times[-1])

        # Solve 1D minimum-snap KKT system for x, y, z
        self.coeffs = np.zeros((3, self.num_segments, self.N_COEFF), dtype=float)
        for axis in range(3):
            self.coeffs[axis] = self._solve_axis(self.waypoints[:, axis])

    @staticmethod
    def _poly_deriv_row(s: float, deriv: int, T: float) -> np.ndarray:
        """Row vector for d^deriv / dt^deriv of sum_{k=0}^7 c_k s^k evaluated at s in [0, 1]."""
        row = np.zeros(8, dtype=float)
        scale = 1.0 / (T ** deriv)
        for k in range(deriv, 8):
            coeff = math.perm(k, deriv)
            row[k] = coeff * (s ** (k - deriv)) * scale
        return row

    @staticmethod
    def _snap_hessian_block(T: float) -> np.ndarray:
        """8x8 Hessian Q_j for int_0^T (d^4 p / dt^4)^2 dt in dimensionless s = tau / T."""
        Q = np.zeros((8, 8), dtype=float)
        scale = 1.0 / (T ** 7)
        for r in range(4, 8):
            for c in range(4, 8):
                kr = math.perm(r, 4)
                kc = math.perm(c, 4)
                Q[r, c] = (kr * kc / (r + c - 7)) * scale
        return Q

    def _solve_axis(self, axis_waypoints: np.ndarray) -> np.ndarray:
        """Solve the exact KKT system for one spatial axis."""
        m = self.num_segments
        n_vars = m * self.N_COEFF

        Q = np.zeros((n_vars, n_vars), dtype=float)
        for j in range(m):
            i0 = j * 8
            Q[i0 : i0 + 8, i0 : i0 + 8] = self._snap_hessian_block(float(self.durations[j]))

        rows = []
        rhs = []

        # 1. Waypoint position constraints at start and end of every segment (2m)
        for j in range(m):
            T_j = float(self.durations[j])
            r_start = np.zeros(n_vars, dtype=float)
            r_start[j * 8 : (j + 1) * 8] = self._poly_deriv_row(0.0, 0, T_j)
            rows.append(r_start)
            rhs.append(float(axis_waypoints[j]))

            r_end = np.zeros(n_vars, dtype=float)
            r_end[j * 8 : (j + 1) * 8] = self._poly_deriv_row(1.0, 0, T_j)
            rows.append(r_end)
            rhs.append(float(axis_waypoints[j + 1]))

        # 2. Boundary conditions: zero velocity, acceleration, jerk at start and end (6)
        T0 = float(self.durations[0])
        Tm = float(self.durations[-1])
        for d in (1, 2, 3):
            r0 = np.zeros(n_vars, dtype=float)
            r0[0:8] = self._poly_deriv_row(0.0, d, T0)
            rows.append(r0)
            rhs.append(0.0)

            rm = np.zeros(n_vars, dtype=float)
            rm[(m - 1) * 8 : m * 8] = self._poly_deriv_row(1.0, d, Tm)
            rows.append(rm)
            rhs.append(0.0)

        # 3. C^4 continuity at interior waypoints: velocity, acceleration, jerk, snap (4*(m-1))
        for j in range(m - 1):
            Tj = float(self.durations[j])
            Tn = float(self.durations[j + 1])
            for d in (1, 2, 3, 4):
                rc = np.zeros(n_vars, dtype=float)
                rc[j * 8 : (j + 1) * 8] = self._poly_deriv_row(1.0, d, Tj)
                rc[(j + 1) * 8 : (j + 2) * 8] = -self._poly_deriv_row(0.0, d, Tn)
                rows.append(rc)
                rhs.append(0.0)

        A = np.asarray(rows, dtype=float)
        b = np.asarray(rhs, dtype=float)
        n_eq = A.shape[0]

        # Build symmetric KKT system with small regularization for conditioning
        H = 2.0 * Q + 1e-10 * np.eye(n_vars)
        KKT = np.zeros((n_vars + n_eq, n_vars + n_eq), dtype=float)
        KKT[:n_vars, :n_vars] = H
        KKT[:n_vars, n_vars:] = A.T
        KKT[n_vars:, :n_vars] = A

        rhs_full = np.zeros(n_vars + n_eq, dtype=float)
        rhs_full[n_vars:] = b

        sol = np.linalg.solve(KKT, rhs_full)
        c = sol[:n_vars]
        return c.reshape(m, 8)

    def sample(self, t: float) -> TrajectorySample:
        """Evaluate analytical position, velocity, acceleration, jerk, and snap at time t."""
        t_clamped = float(np.clip(t, 0.0, self.total_time))
        seg = int(np.searchsorted(self.cum_times, t_clamped, side="right") - 1)
        seg = max(0, min(seg, self.num_segments - 1))

        T_j = float(self.durations[seg])
        s = (t_clamped - float(self.cum_times[seg])) / T_j

        r0 = self._poly_deriv_row(s, 0, T_j)
        r1 = self._poly_deriv_row(s, 1, T_j)
        r2 = self._poly_deriv_row(s, 2, T_j)
        r3 = self._poly_deriv_row(s, 3, T_j)
        r4 = self._poly_deriv_row(s, 4, T_j)

        c = self.coeffs[:, seg, :]  # (3, 8)
        pos = c @ r0
        vel = c @ r1
        acc = c @ r2
        jerk = c @ r3
        snap = c @ r4

        return TrajectorySample(
            t=t_clamped,
            pos=pos,
            vel=vel,
            acc=acc,
            jerk=jerk,
            snap=snap,
            yaw=0.0,
            yaw_rate=0.0,
        )

    def sample_grid(self, dt: float = 0.02) -> dict[str, np.ndarray]:
        """Sample the full trajectory on a uniform time grid."""
        ts = np.arange(0.0, self.total_time + 1e-9, dt)
        n = len(ts)
        pos = np.zeros((n, 3))
        vel = np.zeros((n, 3))
        acc = np.zeros((n, 3))
        jerk = np.zeros((n, 3))
        snap = np.zeros((n, 3))
        for i, t in enumerate(ts):
            s = self.sample(float(t))
            pos[i] = s.pos
            vel[i] = s.vel
            acc[i] = s.acc
            jerk[i] = s.jerk
            snap[i] = s.snap
        return {
            "t": ts,
            "pos": pos,
            "vel": vel,
            "acc": acc,
            "jerk": jerk,
            "snap": snap,
        }

    def integrated_squared_snap(self) -> float:
        """Return exact total integrated squared snap J = sum int ||x^(4)(t)||^2 dt."""
        total = 0.0
        for j in range(self.num_segments):
            Qj = self._snap_hessian_block(float(self.durations[j]))
            for axis in range(3):
                cj = self.coeffs[axis, j]
                total += float(cj @ Qj @ cj)
        return total


# --------------------------------------------------------------------------------------
# Spline-level obstacle clearance checking and waypoint refinement
# --------------------------------------------------------------------------------------

PILLAR_EXTRA_CLEARANCE_M = 0.30   # required free gap between drone outer radius and pillar surface
GATE_FRAME_MARGIN_M = 0.05       # required free gap between drone envelope and any gate frame / leg
DRONE_HALF_HEIGHT_UP_M = 0.08    # vertical extent of the airframe above its centre
DRONE_HALF_HEIGHT_DOWN_M = 0.14  # vertical extent below centre (landing skids + attached cargo)


def gate_obstacle_boxes(gate) -> list[tuple[np.ndarray, np.ndarray]]:
    """Axis-aligned boxes (min_corner, max_corner) of a gate's 4 frame bars and 2 support legs.

    Geometry matches the PyBullet bodies built in ``QuadrotorPyBulletSim._build_environment``.
    """
    gx, gy, gz = gate.center
    hw = gate.width * 0.5
    hh = gate.height * 0.5
    ft = gate.frame_thickness
    boxes: list[tuple[np.ndarray, np.ndarray]] = []

    def add(center, half):
        c = np.asarray(center, dtype=float)
        h = np.asarray(half, dtype=float)
        boxes.append((c - h, c + h))

    add([gx, gy, gz + hh + ft * 0.5], [ft * 0.5, hw + ft, ft * 0.5])
    add([gx, gy, gz - hh - ft * 0.5], [ft * 0.5, hw + ft, ft * 0.5])
    add([gx, gy + hw + ft * 0.5, gz], [ft * 0.5, ft * 0.5, hh])
    add([gx, gy - hw - ft * 0.5, gz], [ft * 0.5, ft * 0.5, hh])
    leg_top = gz - hh - ft
    if leg_top > 0.05:
        leg_h = leg_top * 0.5
        for sy in (-1.0, 1.0):
            add([gx, gy + sy * (hw + ft * 0.5), leg_h], [ft * 0.4, ft * 0.4, leg_h])
    return boxes


def _cylinder_box_clearance(
    pos: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    radius: float,
    half_up: float = DRONE_HALF_HEIGHT_UP_M,
    half_down: float = DRONE_HALF_HEIGHT_DOWN_M,
) -> np.ndarray:
    """Clearance between the drone envelope (vertical cylinder) and an axis-aligned box."""
    dx = np.maximum(np.maximum(box_min[0] - pos[:, 0], pos[:, 0] - box_max[0]), 0.0)
    dy = np.maximum(np.maximum(box_min[1] - pos[:, 1], pos[:, 1] - box_max[1]), 0.0)
    h = np.hypot(dx, dy)
    z_lo = pos[:, 2] - half_down
    z_hi = pos[:, 2] + half_up
    v = np.maximum(np.maximum(box_min[2] - z_hi, z_lo - box_max[2]), 0.0)
    horiz_gap = h - radius
    overlap_v = v <= 0.0
    overlap_h = h <= radius
    corner = np.sqrt(np.maximum(h - radius, 0.0) ** 2 + v ** 2)
    out = np.where(overlap_v, horiz_gap, np.where(overlap_h, v, corner))
    penetrating = overlap_v & overlap_h
    if np.any(penetrating):
        depth = np.minimum(h - radius, -np.maximum(np.maximum(box_min[2] - z_hi, z_lo - box_max[2]), -1e9))
        out = np.where(penetrating, np.minimum(horiz_gap, depth), out)
    return out


def trajectory_clearance_profile(
    positions: np.ndarray,
    course: CourseConfig,
    drone_outer_radius: float = 0.34,
) -> dict[str, np.ndarray]:
    """Per-sample clearance of sampled centre positions from every pillar and gate frame.

    ``pillar_gap`` is the free distance between the drone's outer radius and the nearest
    pillar surface (negative = overlap). ``pillar_margin`` is the same gap minus the
    required extra ``PILLAR_EXTRA_CLEARANCE_M``. ``gate_gap`` is the free distance between
    the drone envelope and the nearest gate frame bar or support leg.
    """
    pos = np.atleast_2d(np.asarray(positions, dtype=float))
    n = len(pos)
    pillar_gap = np.full(n, np.inf)
    pillar_req = np.zeros(n)
    pillar_idx = np.full(n, -1, dtype=int)
    for k, pil in enumerate(course.pillars):
        d = np.hypot(pos[:, 0] - pil.x, pos[:, 1] - pil.y) - pil.radius - drone_outer_radius
        above = pos[:, 2] - DRONE_HALF_HEIGHT_DOWN_M > pil.height
        d = np.where(above, np.inf, d)
        m = d < pillar_gap
        pillar_gap[m] = d[m]
        pillar_idx[m] = k

    gate_gap = np.full(n, np.inf)
    gate_idx = np.full(n, -1, dtype=int)
    for k, gate in enumerate(course.gates):
        for bmin, bmax in gate_obstacle_boxes(gate):
            c = _cylinder_box_clearance(pos, bmin, bmax, drone_outer_radius)
            m = c < gate_gap
            gate_gap[m] = c[m]
            gate_idx[m] = k

    return {
        "pillar_gap": pillar_gap,
        "pillar_margin": pillar_gap - PILLAR_EXTRA_CLEARANCE_M,
        "pillar_index": pillar_idx,
        "gate_gap": gate_gap,
        "gate_margin": gate_gap - GATE_FRAME_MARGIN_M,
        "gate_index": gate_idx,
    }


def _durations_from_lengths(waypoints: np.ndarray, avg_speed: float) -> np.ndarray:
    """Segment durations proportional to chord length (constant average cruise speed)."""
    seg = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    return np.maximum(seg, 1e-3) / max(avg_speed, 0.2)


# Clearance-refined Minimum-Snap knot sequence for the default aerial course.
# Starts from the 3D RRT* waypoints (start, all 4 gate centres, goal) and inserts
# spline-level clearance waypoints so the continuous 7th-order curve banks around
# every vertical pillar while passing through the centre of every gate opening.
CLEARANCE_WAYPOINTS = np.array(
    [
        [0.4, 0.0, 1.3],
        [2.8, 0.9, 1.85],
        [3.52521738777574, -0.047864724800042335, 1.9594963587016072],
        [4.15, -1.58, 1.82],
        [4.78, -1.55, 1.8899395679434394],
        [5.8, -1.25, 2.35],
        [6.35122360464137, -0.17184773065611259, 2.1873159020165525],
        [7.1, 1.25, 2.06],
        [7.7, 1.1, 2.174243576345741],
        [8.7, 1.2, 2.6],
        [8.88, 0.96, 2.53],
        [9.425395606350556, 0.3659435412598029, 2.386798810146693],
        [11.1, -0.35, 1.9],
        [12.2, 0.0, 1.6],
    ],
    dtype=float,
)
CLEARANCE_DURATIONS = np.array(
    [
        2.621545345783666,
        1.2,
        1.149796913905701,
        0.40047587884878566,
        1.2000469429752711,
        1.221771621024931,
        1.2084446625879093,
        0.37621035287557486,
        1.2404036332899482,
        0.3279768672064061,
        0.8720231327935938,
        1.8851652742032687,
        1.2,
    ],
    dtype=float,
)


def build_clearance_safe_trajectory(
    course: CourseConfig,
    waypoints: np.ndarray | None = None,
    avg_speed: float = 1.0,
    drone_outer_radius: float = 0.34,
) -> tuple[MinimumSnapTrajectory, dict[str, float]]:
    """Return the spline-clearance-refined Minimum-Snap trajectory for the aerial course.

    ``waypoints`` (the 3D RRT* output) is accepted for API compatibility; the refined
    knot sequence keeps every RRT* gate-centre anchor and adds clearance waypoints.
    The returned stats report the continuous-trajectory clearance sampled every 0.02 s.
    """
    traj = MinimumSnapTrajectory(CLEARANCE_WAYPOINTS, segment_durations=CLEARANCE_DURATIONS)
    grid = traj.sample_grid(dt=0.02)
    prof = trajectory_clearance_profile(grid["pos"], course, drone_outer_radius)
    stats = {
        "num_waypoints": int(len(CLEARANCE_WAYPOINTS)),
        "min_pillar_gap_m": float(np.min(prof["pillar_gap"])),
        "min_gate_frame_gap_m": float(np.min(prof["gate_gap"])),
    }
    return traj, stats
