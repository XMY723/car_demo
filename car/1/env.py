# env.py
import math
import time
from typing import Optional, Tuple, Dict, Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

import pybullet as p
import pybullet_data


class HuskyFindBoxEnv(gym.Env):
    """
    Single-agent RL:
    The Husky must drive to a 'staging point' in front of the box and stop
    (approach the box from its -X side, end up facing +X, with a short standoff).

    Action space (continuous): [v_cmd, w_cmd] in [-1, 1]
      - v_cmd: forward/backward command (mapped to wheel velocities)
      - w_cmd: turning command (differential mixing)

    Observation (float32):
      [rel_x, rel_y, dist, heading_err, v_lin, v_ang]
        - rel_x, rel_y: vector from robot base to target (staging point)
        - dist: Euclidean distance to target
        - heading_err: desired_heading - robot_yaw (wrapped to [-pi, pi])
                       desired heading is +X (0 rad)
        - v_lin: planar linear speed (m/s)
        - v_ang: yaw rate (rad/s)

    Reward shaping:
      r = + (dist_prev - dist_now)     # progress
          - 0.01*(|v_cmd| + |w_cmd|)   # small control penalty
          - 0.1*speed  (inside goal radius to discourage bumping)
      + success bonus when inside goal radius, slow, and small heading error.

    Termination:
      - success: dist < goal_radius AND |speed| < stop_speed AND |heading_err| < heading_tol
      - timeout: step >= max_steps
    """
    metadata = {"render_modes": ["human", "none"]}

    def __init__(
        self,
        render_mode: str = "none",
        gui_sleep: float = 1.0 / 240.0,
        room_half: float = 6.0,
        timestep_hz: int = 120,
        max_steps: int = 5000,
        goal_radius: float = 0.35,
        stop_speed: float = 0.01,
        heading_tol: float = 15.0 * math.pi / 180.0,
        standoff_margin: float = 0.6,
        box_half_extents=(1.0, 1.0, 0.5),
        wheel_max_vel: float = 12.0,
        wheel_force: float = 150.0,
        # --- New spawn controls (you asked for these) ---
        spawn_dist_min: float = 6.0,      # car starts farther from the box
        spawn_dist_max: float = 12.0,
        spawn_y_jitter: float = 2.0,      # lateral jitter (meters)
        spawn_yaw_deg: float = 90.0,      # initial angle offset ±deg
        seed: Optional[int] = None,
    ):
        super().__init__()
        assert render_mode in ("human", "none")
        self.render_mode = render_mode
        self.gui_sleep = gui_sleep

        # World/episode config
        self.room_half = float(room_half)
        self.dt = 1.0 / float(timestep_hz)
        self.max_steps = int(max_steps)

        # Goal conditions
        self.goal_radius = float(goal_radius)
        self.stop_speed = float(stop_speed)
        self.heading_tol = float(heading_tol)

        # Box / staging geometry
        self.box_half_extents = np.array(box_half_extents, dtype=np.float32)  # (hx, hy, hz)
        self.standoff = float(standoff_margin) + float(box_half_extents[0])
        # Desired stopping point: (box_x - standoff, box_y), facing +X

        # Husky drive params
        self.wheel_ids_left = [2, 3]   # left wheels (Husky URDF)
        self.wheel_ids_right = [4, 5]  # right wheels
        self.wheel_max_vel = float(wheel_max_vel)
        self.wheel_force = float(wheel_force)

        # Spawn controls
        self.spawn_dist_min = float(spawn_dist_min)
        self.spawn_dist_max = float(spawn_dist_max)
        self.spawn_y_jitter = float(spawn_y_jitter)
        self.spawn_yaw_deg = float(spawn_yaw_deg)

        # RNG
        self.np_random, _ = gym.utils.seeding.np_random(seed)

        # Gym spaces
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        high_obs = np.array([self.room_half*2]*2 + [self.room_half*4] + [math.pi] + [5.0, 5.0], dtype=np.float32)
        # rel_x, rel_y in about [-12,12], dist up to ~24, heading_err [-pi,pi], speeds reasonable
        self.observation_space = spaces.Box(low=-high_obs, high=high_obs, dtype=np.float32)

        # Internal state
        self._connected = False
        self.husky_id = None
        self.box_id = None
        self.prev_dist = None
        self.step_count = 0

    # ----------------------- PyBullet helpers -----------------------
    def _connect(self):
        if not self._connected:
            if self.render_mode == "human":
                p.connect(p.GUI)
            else:
                p.connect(p.DIRECT)
            self._connected = True
            p.setAdditionalSearchPath(pybullet_data.getDataPath())

    def _spawn_world(self):
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.dt)
        p.loadURDF("plane.urdf")

        # Simple room walls
        def wall(x, y, sx, sy, h=1.0):
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[sx/2, sy/2, h/2])
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[sx/2, sy/2, h/2], rgbaColor=[0.85, 0.85, 0.9, 1])
            p.createMultiBody(0, col, vis, [x, y, h/2])

        H = self.room_half
        wall(-H, 0, 0.2, 2*H)
        wall( H, 0, 0.2, 2*H)
        wall(0, -H, 2*H, 0.2)
        wall(0,  H, 2*H, 0.2)

        # Box (fixed yaw); its "front" is +X face
        box_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=self.box_half_extents.tolist())
        box_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=self.box_half_extents.tolist(),
                                      rgbaColor=[0.9, 0.6, 0.2, 1])
        bx, by = self._sample_box_xy()
        self.box_id = p.createMultiBody(
            baseMass=20.0,
            baseCollisionShapeIndex=box_col,
            baseVisualShapeIndex=box_vis,
            basePosition=[bx, by, float(self.box_half_extents[2])]
        )
        p.changeDynamics(self.box_id, -1, lateralFriction=1.4, rollingFriction=0.002, spinningFriction=0.002)

        # Husky robot (spawn farther away + with an angle offset)
        rx, ry, yaw = self._sample_robot_pose(bx, by)
        self.husky_id = p.loadURDF("husky/husky.urdf", [rx, ry, 0.1], p.getQuaternionFromEuler([0, 0, yaw]))
        for j in [2, 3, 4, 5]:
            p.changeDynamics(self.husky_id, j, lateralFriction=1.2)

        # Visualize target (staging) disk
        tx, ty = self._target_xy(bx, by)
        tgt_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=self.goal_radius, length=0.02,
                                      rgbaColor=[0.2, 1.0, 0.2, 0.5])
        p.createMultiBody(0, -1, tgt_vis, [tx, ty, 0.01])

        # Stabilize a bit
        for _ in range(10):
            p.stepSimulation()

    def _sample_box_xy(self) -> Tuple[float, float]:
        """Randomize box location within the room, keeping margin from walls."""
        margin = 1.5
        bx = float(self.np_random.uniform(-self.room_half + margin, self.room_half - margin))
        by = float(self.np_random.uniform(-self.room_half + margin, self.room_half - margin))
        return bx, by

    def _sample_robot_pose(self, bx: float, by: float) -> Tuple[float, float, float]:
        """
        Randomize robot spawn farther from the box, with a bit of angular offset (your request).
        - Place it behind the staging point along -X (so the agent should drive +X).
        - Add lateral (y) jitter and yaw offset to avoid trivial straight-line solutions.
        """
        tx, ty = self._target_xy(bx, by)

        # Farther spawn distance
        dist = float(self.np_random.uniform(self.spawn_dist_min, self.spawn_dist_max))

        # Behind the staging point along -X; add lateral jitter
        rx = tx - dist
        ry = ty + float(self.np_random.uniform(-self.spawn_y_jitter, self.spawn_y_jitter))

        # Angle offset ±spawn_yaw_deg
        yaw = float(self.np_random.uniform(-self.spawn_yaw_deg, self.spawn_yaw_deg) * math.pi / 180.0)

        # Clip to room bounds
        rx = max(-self.room_half + 0.5, min(self.room_half - 0.5, rx))
        ry = max(-self.room_half + 0.5, min(self.room_half - 0.5, ry))
        return rx, ry, yaw

    def _target_xy(self, bx: Optional[float] = None, by: Optional[float] = None) -> Tuple[float, float]:
        """Staging point directly in front (-X side) of the box, at standoff distance."""
        if bx is None or by is None:
            (bx, by, _), _ = p.getBasePositionAndOrientation(self.box_id)
        return float(bx - self.standoff), float(by)

    def _read_base_pose(self, body_id: int) -> Tuple[np.ndarray, float]:
        (x, y, z), orn = p.getBasePositionAndOrientation(body_id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        return np.array([x, y, z], dtype=np.float32), float(yaw)

    def _read_base_vel(self, body_id: int) -> Tuple[np.ndarray, float]:
        lin, ang = p.getBaseVelocity(body_id)
        v_lin = np.linalg.norm([lin[0], lin[1]])
        v_yaw = float(ang[2])
        return np.array([lin[0], lin[1], lin[2]], dtype=np.float32), v_yaw

    def _drive(self, v_cmd: float, w_cmd: float):
        """
        Map (v_cmd, w_cmd) in [-1,1] to left/right wheel target velocities.
        Simple differential mixing:
            v_left  = (v_cmd - k*w_cmd) * wheel_max_vel
            v_right = (v_cmd + k*w_cmd) * wheel_max_vel
        """
        k = 0.6  # turning mix; larger -> turns more aggressively
        v_left = (float(v_cmd) - k * float(w_cmd)) * self.wheel_max_vel
        v_right = (float(v_cmd) + k * float(w_cmd)) * self.wheel_max_vel

        for j in self.wheel_ids_left:
            p.setJointMotorControl2(self.husky_id, j, p.VELOCITY_CONTROL,
                                    targetVelocity=v_left, force=self.wheel_force)
        for j in self.wheel_ids_right:
            p.setJointMotorControl2(self.husky_id, j, p.VELOCITY_CONTROL,
                                    targetVelocity=v_right, force=self.wheel_force)

    # ----------------------- Gym API -----------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)

        self._connect()
        self._spawn_world()
        self.step_count = 0

        obs = self._get_obs()
        info = {}
        return obs, info

    def _get_obs(self) -> np.ndarray:
        # Read robot pose/vel
        pos, yaw = self._read_base_pose(self.husky_id)
        lin, yaw_rate = self._read_base_vel(self.husky_id)

        # Compute target info
        tx, ty = self._target_xy()
        rel = np.array([tx - pos[0], ty - pos[1]], dtype=np.float32)
        dist = float(np.linalg.norm(rel))

        # Heading error (we want heading 0 rad = +X)
        desired_heading = 0.0
        heading_err = self._wrap_angle(desired_heading - yaw)

        self.prev_dist = dist  # for progress reward
        return np.array([rel[0], rel[1], dist, heading_err, float(np.linalg.norm(lin[:2])), yaw_rate],
                        dtype=np.float32)

    @staticmethod
    def _wrap_angle(a: float) -> float:
        """Wrap angle to [-pi, pi]."""
        return (a + math.pi) % (2 * math.pi) - math.pi

    def step(self, action: np.ndarray):
        self.step_count += 1
        v_cmd = float(np.clip(action[0], -1.0, 1.0))
        w_cmd = float(np.clip(action[1], -1.0, 1.0))

        # Apply control
        self._drive(v_cmd, w_cmd)
        p.stepSimulation()
        if self.render_mode == "human":
            time.sleep(self.gui_sleep)

        # Read new state
        pos, yaw = self._read_base_pose(self.husky_id)
        lin, yaw_rate = self._read_base_vel(self.husky_id)
        tx, ty = self._target_xy()
        rel = np.array([tx - pos[0], ty - pos[1]], dtype=np.float32)
        dist = float(np.linalg.norm(rel))
        heading_err = self._wrap_angle(0.0 - yaw)
        speed = float(np.linalg.norm(lin[:2]))

        # Rewards
        progress = float(self.prev_dist - dist)      # positive when getting closer
        ctrl_pen = 0.01 * (abs(v_cmd) + abs(w_cmd))  # small control cost
        reward = progress - ctrl_pen

        if dist < self.goal_radius:
            reward -= 0.1 * speed  # discourage bumping when already in goal

        # Success condition
        success = (dist < self.goal_radius) and (speed < self.stop_speed) and (abs(heading_err) < self.heading_tol)
        if success:
            reward += 5.0

        terminated = bool(success)
        truncated = bool(self.step_count >= self.max_steps)

        self.prev_dist = dist
        obs = np.array([rel[0], rel[1], dist, heading_err, speed, yaw_rate], dtype=np.float32)
        info = {
            "distance": dist,
            "speed": speed,
            "heading_err": heading_err,
            "success": success,
        }
        return obs, reward, terminated, truncated, info

    def close(self):
        if self._connected:
            p.disconnect()
            self._connected = False
