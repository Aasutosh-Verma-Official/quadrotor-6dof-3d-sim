"""Real 3D rigid-body PyBullet quadrotor physics simulator with gates, pillars, wind gusts, and payload drop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
import numpy as np
import pybullet as p

from quadrotor_sim.config import CourseConfig, DisturbanceConfig, QuadrotorParams
from quadrotor_sim.controllers import QuadrotorState
from quadrotor_sim.dynamics import QuadrotorDynamics, quat_xyzw_to_rotmat, rotmat_to_euler, wrap_angle
from quadrotor_sim.ekf_3d import EKF3D
from quadrotor_sim.trajectory import MinimumSnapTrajectory
from quadrotor_sim.urdf_builder import write_floor_grid_texture, write_quadrotor_urdf


@dataclass
class FlightLog:
    """Full recorded telemetry from one 3D PyBullet physics flight."""

    controller_name: str
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    euler: np.ndarray
    omega_body: np.ndarray
    ref_pos: np.ndarray
    ref_vel: np.ndarray
    pos_error: np.ndarray
    thrust: np.ndarray
    torque: np.ndarray
    rotor_speeds: np.ndarray
    wind_force: np.ndarray
    payload_attached: np.ndarray
    collision_steps: int
    metrics: dict[str, float]


class QuadrotorPyBulletSim:
    """6-DOF PyBullet 3D rigid-body quadrotor simulation environment."""

    def __init__(
        self,
        params: QuadrotorParams | None = None,
        course: CourseConfig | None = None,
        disturbances: DisturbanceConfig | None = None,
        gui: bool = False,
        dt: float = 1.0 / 240.0,
    ) -> None:
        self.params = params or QuadrotorParams()
        self.course = course or CourseConfig()
        self.disturbances = disturbances or DisturbanceConfig()
        self.dyn = QuadrotorDynamics(self.params)
        self.gui = gui
        self.dt = float(dt)

        self.client_id: int | None = None
        self.drone_id: int | None = None
        self.payload_id: int | None = None
        self.payload_constraint_id: int | None = None
        self.payload_attached: bool = False
        self.obstacle_ids: list[int] = []
        self.rotor_joint_indices: list[int] = []
        self._rotor_angles = np.zeros(4, dtype=float)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="quad3d_")

    def connect(self) -> None:
        """Initialize PyBullet physics server and build the 3D aerial obstacle course."""
        if self.client_id is not None:
            return
        mode = p.GUI if self.gui else p.DIRECT
        self.client_id = p.connect(mode)
        p.resetSimulation(physicsClientId=self.client_id)
        p.setGravity(0.0, 0.0, -self.params.gravity, physicsClientId=self.client_id)
        p.setTimeStep(self.dt, physicsClientId=self.client_id)
        p.setRealTimeSimulation(0, physicsClientId=self.client_id)

        if self.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client_id)
            p.resetDebugVisualizerCamera(
                cameraDistance=9.5,
                cameraYaw=-25.0,
                cameraPitch=-28.0,
                cameraTargetPosition=[6.0, 0.0, 1.6],
                physicsClientId=self.client_id,
            )

        self._build_environment()
        self._spawn_quadrotor(self.course.start_pos)

    def close(self) -> None:
        if self.client_id is not None:
            p.disconnect(physicsClientId=self.client_id)
            self.client_id = None
        self._tmpdir.cleanup()

    def _build_environment(self) -> None:
        cid = self.client_id
        self.obstacle_ids.clear()

        # Textured arena floor
        tex_path = write_floor_grid_texture(Path(self._tmpdir.name) / "floor_grid.png")
        tex_id = p.loadTexture(str(tex_path), physicsClientId=cid)
        floor_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[18.0, 10.0, 0.1], physicsClientId=cid)
        floor_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[18.0, 10.0, 0.1],
            rgbaColor=[0.92, 0.94, 0.97, 1.0],
            physicsClientId=cid,
        )
        floor_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=floor_col,
            baseVisualShapeIndex=floor_vis,
            basePosition=[6.0, 0.0, -0.1],
            physicsClientId=cid,
        )
        p.changeVisualShape(floor_id, -1, textureUniqueId=tex_id, physicsClientId=cid)

        # Start and goal landing pads
        self._create_pad(self.course.start_pos[0], self.course.start_pos[1], [0.16, 0.68, 0.36, 1.0])
        self._create_pad(self.course.goal_pos[0], self.course.goal_pos[1], [0.12, 0.48, 0.88, 1.0])

        # 3D racing/inspection gates
        for gate in self.course.gates:
            gx, gy, gz = gate.center
            hw = gate.width * 0.5
            hh = gate.height * 0.5
            ft = gate.frame_thickness
            # Top, bottom, left, right frame bars (collision obstacles)
            bars = [
                ([gx, gy, gz + hh + ft * 0.5], [ft * 0.5, hw + ft, ft * 0.5], [0.95, 0.38, 0.10, 1.0]),
                ([gx, gy, gz - hh - ft * 0.5], [ft * 0.5, hw + ft, ft * 0.5], [0.95, 0.38, 0.10, 1.0]),
                ([gx, gy + hw + ft * 0.5, gz], [ft * 0.5, ft * 0.5, hh], [0.98, 0.98, 0.98, 1.0]),
                ([gx, gy - hw - ft * 0.5, gz], [ft * 0.5, ft * 0.5, hh], [0.98, 0.98, 0.98, 1.0]),
            ]
            for pos, half_ext, rgba in bars:
                bid = self._create_static_box(pos, half_ext, rgba)
                self.obstacle_ids.append(bid)

            # Support legs from bottom bar down to floor
            leg_top = gz - hh - ft
            if leg_top > 0.05:
                leg_h = leg_top * 0.5
                for sy in (-1.0, 1.0):
                    lid = self._create_static_box(
                        [gx, gy + sy * (hw + ft * 0.5), leg_h],
                        [ft * 0.4, ft * 0.4, leg_h],
                        [0.32, 0.36, 0.42, 1.0],
                    )
                    self.obstacle_ids.append(lid)

        # Vertical obstacle pillars
        for pil in self.course.pillars:
            col = p.createCollisionShape(
                p.GEOM_CYLINDER, radius=pil.radius, height=pil.height, physicsClientId=cid
            )
            vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=pil.radius,
                length=pil.height,
                rgbaColor=[0.24, 0.32, 0.46, 1.0],
                physicsClientId=cid,
            )
            pid = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[pil.x, pil.y, pil.height * 0.5],
                physicsClientId=cid,
            )
            self.obstacle_ids.append(pid)

            # High-contrast yellow hazard band on each pillar (visual only)
            band_vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=pil.radius,
                length=0.22,
                rgbaColor=[0.96, 0.78, 0.12, 1.0],
                physicsClientId=cid,
            )
            p.createMultiBody(
                baseMass=0.0,
                baseVisualShapeIndex=band_vis,
                basePosition=[pil.x, pil.y, 1.9],
                physicsClientId=cid,
            )

        # 3D visual landmark beacons for EKF range-bearing localization
        for bx, by, bz in self.course.beacons:
            ped_vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=0.05,
                length=bz,
                rgbaColor=[0.35, 0.40, 0.46, 1.0],
                physicsClientId=cid,
            )
            p.createMultiBody(
                baseMass=0.0,
                baseVisualShapeIndex=ped_vis,
                basePosition=[bx, by, bz * 0.5],
                physicsClientId=cid,
            )
            orb_vis = p.createVisualShape(
                p.GEOM_SPHERE,
                radius=0.11,
                rgbaColor=[0.08, 0.85, 0.62, 1.0],
                physicsClientId=cid,
            )
            p.createMultiBody(
                baseMass=0.0,
                baseVisualShapeIndex=orb_vis,
                basePosition=[bx, by, bz],
                physicsClientId=cid,
            )

    def _create_pad(self, x: float, y: float, rgba: list[float]) -> None:
        vis = p.createVisualShape(
            p.GEOM_CYLINDER, radius=0.45, length=0.02, rgbaColor=rgba, physicsClientId=self.client_id
        )
        p.createMultiBody(
            baseMass=0.0,
            baseVisualShapeIndex=vis,
            basePosition=[x, y, 0.01],
            physicsClientId=self.client_id,
        )

    def _create_static_box(
        self, pos: list[float], half_extents: list[float], rgba: list[float]
    ) -> int:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents, physicsClientId=self.client_id)
        vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=half_extents, rgbaColor=rgba, physicsClientId=self.client_id
        )
        return p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=pos,
            physicsClientId=self.client_id,
        )

    def _spawn_quadrotor(self, start_pos: tuple[float, float, float]) -> None:
        cid = self.client_id
        urdf_path = write_quadrotor_urdf(Path(self._tmpdir.name) / "quadrotor.urdf", self.params)
        self.drone_id = p.loadURDF(
            str(urdf_path),
            basePosition=list(start_pos),
            baseOrientation=[0.0, 0.0, 0.0, 1.0],
            useFixedBase=False,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=cid,
        )
        p.changeDynamics(
            self.drone_id,
            -1,
            linearDamping=0.0,
            angularDamping=0.0,
            physicsClientId=cid,
        )

        self.rotor_joint_indices = []
        for j in range(p.getNumJoints(self.drone_id, physicsClientId=cid)):
            self.rotor_joint_indices.append(j)
            p.setJointMotorControl2(
                self.drone_id, j, p.VELOCITY_CONTROL, force=0.0, physicsClientId=cid
            )

        # Spawn attachable/releasable bottom cargo payload
        self._spawn_payload(start_pos)

    def _spawn_payload(self, drone_pos: tuple[float, float, float]) -> None:
        cid = self.client_id
        if self.payload_constraint_id is not None:
            p.removeConstraint(self.payload_constraint_id, physicsClientId=cid)
            self.payload_constraint_id = None
        if self.payload_id is not None:
            p.removeBody(self.payload_id, physicsClientId=cid)
            self.payload_id = None

        if self.params.payload_mass <= 0.0:
            self.payload_attached = False
            return

        half_ext = [0.055, 0.055, 0.038]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_ext, physicsClientId=cid)
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_ext,
            rgbaColor=[0.92, 0.68, 0.14, 1.0],
            physicsClientId=cid,
        )
        self.payload_id = p.createMultiBody(
            baseMass=self.params.payload_mass,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[drone_pos[0], drone_pos[1], drone_pos[2] - 0.095],
            physicsClientId=cid,
        )
        self.payload_constraint_id = p.createConstraint(
            parentBodyUniqueId=self.drone_id,
            parentLinkIndex=-1,
            childBodyUniqueId=self.payload_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0.0, 0.0, -0.095],
            childFramePosition=[0.0, 0.0, 0.0],
            physicsClientId=cid,
        )
        self.payload_attached = True

    def reset_drone(self, start_pos: tuple[float, float, float] | None = None) -> None:
        """Reset drone pose, velocity, and reattach bottom payload."""
        cid = self.client_id
        pos = self.course.start_pos if start_pos is None else start_pos
        p.resetBasePositionAndOrientation(
            self.drone_id, list(pos), [0.0, 0.0, 0.0, 1.0], physicsClientId=cid
        )
        p.resetBaseVelocity(
            self.drone_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=cid
        )
        self._rotor_angles[:] = 0.0
        self._spawn_payload(pos)

    def release_payload(self) -> None:
        """Detach bottom payload mid-flight so it falls under gravity."""
        if self.payload_attached and self.payload_constraint_id is not None:
            p.removeConstraint(self.payload_constraint_id, physicsClientId=self.client_id)
            self.payload_constraint_id = None
            self.payload_attached = False

    def get_state(self) -> QuadrotorState:
        """Read exact 6-DOF rigid-body state from PyBullet."""
        cid = self.client_id
        pos, quat = p.getBasePositionAndOrientation(self.drone_id, physicsClientId=cid)
        lin_vel, ang_vel_world = p.getBaseVelocity(self.drone_id, physicsClientId=cid)
        R = quat_xyzw_to_rotmat(np.asarray(quat, dtype=float))
        omega_body = R.T @ np.asarray(ang_vel_world, dtype=float)
        return QuadrotorState(
            pos=np.asarray(pos, dtype=float),
            vel=np.asarray(lin_vel, dtype=float),
            R=R,
            omega_body=omega_body,
        )

    def step_physics(
        self,
        rotor_speeds: np.ndarray,
        wind_force_world: np.ndarray,
        wind_torque_body: np.ndarray,
    ) -> bool:
        """Apply per-rotor thrust forces, reaction drag torques, aero drag, and wind in PyBullet."""
        cid = self.client_id
        state = self.get_state()
        forces, yaw_torques = self.dyn.rotor_forces_and_torques(rotor_speeds)

        # Apply each rotor's upward thrust at its exact hub position in body frame
        for i in range(4):
            p.applyExternalForce(
                objectUniqueId=self.drone_id,
                linkIndex=-1,
                forceObj=[0.0, 0.0, float(forces[i])],
                posObj=self.dyn.rotor_positions[i].tolist(),
                flags=p.LINK_FRAME,
                physicsClientId=cid,
            )

        # Net yaw reaction drag torque + wind turbulence torque in body frame
        net_yaw_tau = float(np.sum(yaw_torques))
        total_body_torque = np.array([0.0, 0.0, net_yaw_tau], dtype=float) + wind_torque_body
        p.applyExternalTorque(
            objectUniqueId=self.drone_id,
            linkIndex=-1,
            torqueObj=total_body_torque.tolist(),
            flags=p.LINK_FRAME,
            physicsClientId=cid,
        )

        # Linear aerodynamic drag + 3D wind gust in world frame
        drag_force = -(self.params.drag_matrix @ state.vel)
        total_world_force = drag_force + wind_force_world
        p.applyExternalForce(
            objectUniqueId=self.drone_id,
            linkIndex=-1,
            forceObj=total_world_force.tolist(),
            posObj=state.pos.tolist(),
            flags=p.WORLD_FRAME,
            physicsClientId=cid,
        )

        # Advance visual spinning rotor angles
        self._rotor_angles += self.dyn.rotor_spin_dirs * rotor_speeds * self.dt * 0.12
        for j, angle in zip(self.rotor_joint_indices, self._rotor_angles):
            p.resetJointState(self.drone_id, j, float(angle), physicsClientId=cid)

        p.stepSimulation(physicsClientId=cid)

        # Check real PyBullet contact points of the airframe (and attached cargo)
        # against every gate frame bar, gate leg, and vertical pillar.
        for obs_id in self.obstacle_ids:
            if p.getContactPoints(bodyA=self.drone_id, bodyB=obs_id, physicsClientId=cid):
                return True
            if (
                self.payload_attached
                and self.payload_id is not None
                and p.getContactPoints(bodyA=self.payload_id, bodyB=obs_id, physicsClientId=cid)
            ):
                return True
        return False

    def min_obstacle_distance(self, max_distance: float = 5.0) -> float:
        """Minimum PyBullet closest-point distance from drone/cargo collision shapes to any gate/pillar."""
        cid = self.client_id
        best = float(max_distance)
        bodies = [self.drone_id]
        if self.payload_attached and self.payload_id is not None:
            bodies.append(self.payload_id)
        for body in bodies:
            for obs_id in self.obstacle_ids:
                for cp in p.getClosestPoints(bodyA=body, bodyB=obs_id, distance=max_distance, physicsClientId=cid):
                    best = min(best, float(cp[8]))
        return best

    def obstacle_shape_report(self) -> list[dict]:
        """Return collision-shape geometry for every registered gate/pillar obstacle body."""
        cid = self.client_id
        out = []
        for obs_id in self.obstacle_ids:
            for sd in p.getCollisionShapeData(obs_id, -1, physicsClientId=cid):
                out.append({"body": int(obs_id), "type": int(sd[2]), "dimensions": tuple(float(v) for v in sd[3])})
        return out

    def render_camera(
        self,
        width: int = 768,
        height: int = 720,
        target: np.ndarray | None = None,
        yaw: float = -24.0,
        pitch: float = -23.0,
        distance: float = 4.2,
    ) -> np.ndarray:
        """Render RGB frame from PyBullet camera for 720p video generation."""
        cid = self.client_id
        if target is None:
            st = self.get_state()
            target = st.pos
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[float(target[0]), float(target[1]), float(target[2])],
            distance=distance,
            yaw=yaw,
            pitch=pitch,
            roll=0.0,
            upAxisIndex=2,
            physicsClientId=cid,
        )
        proj = p.computeProjectionMatrixFOV(
            fov=58.0,
            aspect=float(width) / float(height),
            nearVal=0.1,
            farVal=50.0,
            physicsClientId=cid,
        )
        _, _, rgba, _, _ = p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view,
            projectionMatrix=proj,
            renderer=p.ER_TINY_RENDERER,
            lightDirection=[1.5, -1.0, 3.0],
            lightColor=[1.0, 1.0, 1.0],
            physicsClientId=cid,
        )
        rgb = np.reshape(rgba, (height, width, 4))[:, :, :3].astype(np.uint8)
        return rgb

    def run_flight(
        self,
        controller,
        trajectory: MinimumSnapTrajectory,
        realtime_gui: bool = False,
        frame_callback=None,
        frame_stride: int = 8,
    ) -> FlightLog:
        """Execute a complete 3D PyBullet physics flight along the minimum-snap trajectory."""
        self.connect()
        self.reset_drone(tuple(trajectory.waypoints[0]))
        if hasattr(controller, "reset"):
            controller.reset()

        n_steps = int(round(trajectory.total_time / self.dt))
        t_arr = np.zeros(n_steps)
        pos_arr = np.zeros((n_steps, 3))
        vel_arr = np.zeros((n_steps, 3))
        euler_arr = np.zeros((n_steps, 3))
        omega_arr = np.zeros((n_steps, 3))
        ref_pos_arr = np.zeros((n_steps, 3))
        ref_vel_arr = np.zeros((n_steps, 3))
        err_arr = np.zeros(n_steps)
        thrust_arr = np.zeros(n_steps)
        torque_arr = np.zeros((n_steps, 3))
        rotor_arr = np.zeros((n_steps, 4))
        wind_arr = np.zeros((n_steps, 3))
        payload_arr = np.zeros(n_steps, dtype=bool)

        collision_steps = 0

        for k in range(n_steps):
            t = k * self.dt
            if t >= self.disturbances.payload_drop_time and self.payload_attached:
                self.release_payload()

            state = self.get_state()
            ref = trajectory.sample(t)
            rotors, thrust, torque = controller.compute(state, ref, self.dt)
            wind_f, wind_tau = self.disturbances.wind_wrench(t)

            collided = self.step_physics(rotors, wind_f, wind_tau)
            if collided:
                collision_steps += 1

            t_arr[k] = t
            pos_arr[k] = state.pos
            vel_arr[k] = state.vel
            euler_arr[k] = rotmat_to_euler(state.R)
            omega_arr[k] = state.omega_body
            ref_pos_arr[k] = ref.pos
            ref_vel_arr[k] = ref.vel
            err_arr[k] = float(np.linalg.norm(state.pos - ref.pos))
            thrust_arr[k] = thrust
            torque_arr[k] = torque
            rotor_arr[k] = rotors
            wind_arr[k] = wind_f
            payload_arr[k] = self.payload_attached

            if frame_callback is not None and (k % frame_stride == 0):
                frame_callback(k, t, state, ref, wind_f, self.payload_attached)

            if realtime_gui and self.gui:
                time.sleep(self.dt * 0.5)

        # Compute quantitative performance metrics
        rmse_3d = float(np.sqrt(np.mean(err_arr ** 2)))
        max_err = float(np.max(err_arr))
        final_err = float(err_arr[-1])

        gust1_mask = (t_arr >= self.disturbances.gust1_start) & (
            t_arr <= self.disturbances.gust1_end + 1.0
        )
        gust2_mask = (t_arr >= self.disturbances.gust2_start) & (
            t_arr <= self.disturbances.gust2_end + 1.0
        )
        drop_mask = (t_arr >= self.disturbances.payload_drop_time) & (
            t_arr <= self.disturbances.payload_drop_time + 1.5
        )
        g1 = float(np.max(err_arr[gust1_mask])) if np.any(gust1_mask) else 0.0
        g2 = float(np.max(err_arr[gust2_mask])) if np.any(gust2_mask) else 0.0
        gust_peak = max(g1, g2)
        drop_peak = float(np.max(err_arr[drop_mask])) if np.any(drop_mask) else 0.0
        mean_thrust = float(np.mean(thrust_arr))
        torque_rms = float(np.sqrt(np.mean(np.sum(torque_arr ** 2, axis=1))))

        metrics = {
            "rmse_3d_m": rmse_3d,
            "max_error_m": max_err,
            "gust_peak_error_m": gust_peak,
            "payload_drop_peak_error_m": drop_peak,
            "final_error_m": final_err,
            "mean_thrust_N": mean_thrust,
            "torque_rms_Nm": torque_rms,
            "collision_steps": int(collision_steps),
        }

        return FlightLog(
            controller_name=getattr(controller, "name", controller.__class__.__name__),
            t=t_arr,
            pos=pos_arr,
            vel=vel_arr,
            euler=euler_arr,
            omega_body=omega_arr,
            ref_pos=ref_pos_arr,
            ref_vel=ref_vel_arr,
            pos_error=err_arr,
            thrust=thrust_arr,
            torque=torque_arr,
            rotor_speeds=rotor_arr,
            wind_force=wind_arr,
            payload_attached=payload_arr,
            collision_steps=collision_steps,
            metrics=metrics,
        )


def run_ekf_localization_benchmark(
    flight_log: FlightLog,
    course: CourseConfig,
    gravity: float = 9.81,
    seed: int = 7,
) -> dict[str, object]:
    """Run 3D EKF vs. raw IMU+baro dead-reckoning on the recorded PyBullet 3D flight."""
    rng = np.random.default_rng(seed)
    n = len(flight_log.t)
    dt = float(flight_log.t[1] - flight_log.t[0])

    # True world accelerations via finite differences of true PyBullet velocity
    true_acc_world = np.gradient(flight_log.vel, dt, axis=0)
    g_vec = np.array([0.0, 0.0, -gravity], dtype=float)

    init_state = np.concatenate(
        [flight_log.pos[0], flight_log.vel[0], flight_log.euler[0]]
    )
    ekf = EKF3D(initial_state=init_state, gravity=gravity)

    # Dead-reckoning state (raw IMU + barometer only, no 3D visual beacons)
    dr_pos = flight_log.pos[0].copy()
    dr_vel = flight_log.vel[0].copy()
    dr_euler = flight_log.euler[0].copy()

    ekf_pos = np.zeros((n, 3))
    ekf_std = np.zeros((n, 3))
    dr_pos_hist = np.zeros((n, 3))

    # Realistic MEMS IMU biases + white noise
    accel_bias = np.array([0.14, -0.11, 0.08], dtype=float)
    gyro_bias = np.array([0.004, -0.003, 0.005], dtype=float)
    beacons = np.asarray(course.beacons, dtype=float)

    from quadrotor_sim.dynamics import euler_to_rotmat

    for k in range(n):
        roll, pitch, yaw = flight_log.euler[k]
        R_true = euler_to_rotmat(roll, pitch, yaw)

        # True specific force in body frame: R^T * (a_world - g_vec)
        a_body_true = R_true.T @ (true_acc_world[k] - g_vec)
        a_meas = a_body_true + accel_bias + rng.normal(0.0, 0.16, size=3)
        w_meas = flight_log.omega_body[k] + gyro_bias + rng.normal(0.0, 0.015, size=3)

        # 1. Dead-reckoning integration (raw IMU + barometer altitude at 20 Hz)
        R_dr = euler_to_rotmat(dr_euler[0], dr_euler[1], dr_euler[2])
        a_w_dr = R_dr @ a_meas + g_vec
        dr_pos = dr_pos + dr_vel * dt + 0.5 * a_w_dr * dt * dt
        dr_vel = dr_vel + a_w_dr * dt
        dr_euler = np.array(
            [
                wrap_angle(dr_euler[0] + w_meas[0] * dt),
                float(np.clip(dr_euler[1] + w_meas[1] * dt, -1.35, 1.35)),
                wrap_angle(dr_euler[2] + w_meas[2] * dt),
            ]
        )
        if k % 12 == 0:  # 20 Hz barometer blend for DR altitude
            z_baro = flight_log.pos[k, 2] + float(rng.normal(0.0, 0.08))
            dr_pos[2] = 0.85 * dr_pos[2] + 0.15 * z_baro
        dr_pos_hist[k] = dr_pos

        # 2. 3D EKF prediction at 240 Hz
        ekf.predict(a_meas, w_meas, dt)

        # Barometer + magnetometer updates at 20 Hz
        if k % 12 == 0:
            z_baro = flight_log.pos[k, 2] + float(rng.normal(0.0, 0.08))
            z_mag = wrap_angle(flight_log.euler[k, 2] + float(rng.normal(0.0, 0.03)))
            ekf.update_barometer(z_baro)
            ekf.update_magnetometer(z_mag)

        # Sparse 3D visual-beacon range-bearing updates at 10 Hz (range <= 6.2 m)
        if k % 24 == 0:
            true_p = flight_log.pos[k]
            for b in beacons:
                diff = b - true_p
                rho = float(np.linalg.norm(diff))
                if rho <= 6.2:
                    rho_xy = float(np.hypot(diff[0], diff[1]))
                    az = wrap_angle(float(np.arctan2(diff[1], diff[0])) - yaw)
                    el = float(np.arctan2(diff[2], max(rho_xy, 1e-6)))
                    z_meas = np.array(
                        [
                            rho + float(rng.normal(0.0, 0.055)),
                            wrap_angle(az + float(rng.normal(0.0, 0.020))),
                            el + float(rng.normal(0.0, 0.020)),
                        ]
                    )
                    # Inject 3% spurious outlier detections to exercise Mahalanobis gating
                    if rng.random() < 0.03:
                        z_meas[0] += float(rng.choice([-2.5, 2.5]))
                    ekf.update_beacon(b, z_meas)

        ekf_pos[k] = ekf.x[0:3]
        ekf_std[k] = ekf.position_std()

    ekf_err = np.linalg.norm(ekf_pos - flight_log.pos, axis=1)
    dr_err = np.linalg.norm(dr_pos_hist - flight_log.pos, axis=1)

    ekf_rmse = float(np.sqrt(np.mean(ekf_err ** 2)))
    dr_rmse = float(np.sqrt(np.mean(dr_err ** 2)))
    reduction_pct = 100.0 * (1.0 - ekf_rmse / max(dr_rmse, 1e-9))

    return {
        "t": flight_log.t,
        "true_pos": flight_log.pos,
        "ekf_pos": ekf_pos,
        "ekf_std": ekf_std,
        "dr_pos": dr_pos_hist,
        "ekf_err": ekf_err,
        "dr_err": dr_err,
        "metrics": {
            "ekf_rmse_3d_m": ekf_rmse,
            "dr_rmse_3d_m": dr_rmse,
            "rmse_reduction_pct": reduction_pct,
            "ekf_max_err_m": float(np.max(ekf_err)),
            "dr_max_err_m": float(np.max(dr_err)),
            "ekf_axis_rmse_m": {
                "x": float(np.sqrt(np.mean((ekf_pos[:, 0] - flight_log.pos[:, 0]) ** 2))),
                "y": float(np.sqrt(np.mean((ekf_pos[:, 1] - flight_log.pos[:, 1]) ** 2))),
                "z": float(np.sqrt(np.mean((ekf_pos[:, 2] - flight_log.pos[:, 2]) ** 2))),
            },
            "accepted_beacon_updates": int(ekf.accepted_beacon_updates),
            "rejected_beacon_outliers": int(ekf.rejected_beacon_updates),
        },
    }
