import math
import time
import pybullet as p
import pybullet_data

# =========================
# Configuration parameters
# =========================
TIMESTEP_HZ = 240                 # Physics update rate (Hz)
SIM_DURATION_SEC = 30             # How long to run the demo
WHEEL_IDS = [2, 3, 4, 5]          # Husky's wheel joint indices
HUSKY_TARGET_VEL = 10.0            # Joint target velocity for wheels
HUSKY_MAX_FORCE = 100.0            # Max torque per wheel
GRAVITY = -9.81                   # Gravity (m/s^2)

# Camera settings for top-down follow
CAMERA_DISTANCE = 12.0            # How far the camera sits from the target
CAMERA_PITCH = -89.0              # Camera pitch; near -90 for top-down
CAMERA_YAW = 0.0                  # Yaw (rotate around z)
CAMERA_TARGET_Z = 0.6             # Camera looks at this Z above the ground

# Box properties (as half-extents for PyBullet box creation)
BOX_HALF_EXTENTS = [1.0, 1.0, 0.5]  # [x_half, y_half, z_half]
BOX_MASS = 10.0                      # kg
BOX_START_POS = [0.0, 0.0, BOX_HALF_EXTENTS[2]]  # sits on the ground


# =========================
# Helper functions
# =========================
def euler_to_quat(roll: float, pitch: float, yaw: float):
    """Convert roll-pitch-yaw (in radians) to a PyBullet quaternion."""
    return p.getQuaternionFromEuler([roll, pitch, yaw])


def set_topdown_camera_follow(body_id: int,
                              distance: float = CAMERA_DISTANCE,
                              pitch: float = CAMERA_PITCH,
                              yaw: float = CAMERA_YAW,
                              target_z: float = CAMERA_TARGET_Z):
    """
    Position the debug visualizer camera so it looks straight down at a body.
    Call this each frame to keep the camera centered over the moving target.
    """
    (x, y, _), _ = p.getBasePositionAndOrientation(body_id)
    p.resetDebugVisualizerCamera(
        cameraDistance=distance,
        cameraYaw=yaw,
        cameraPitch=pitch,
        cameraTargetPosition=[x, y, target_z]
    )


def set_husky_friction(husky_id: int, lateral_friction: float = 1.0):
    """Set lateral friction for all Husky wheels to improve pushing grip."""
    for w in WHEEL_IDS:
        p.changeDynamics(husky_id, w, lateralFriction=lateral_friction)


def drive_husky(husky_id: int,
                target_velocity: float = HUSKY_TARGET_VEL,
                max_force: float = HUSKY_MAX_FORCE):
    """
    Apply the same wheel velocity to all four wheels of a Husky.
    This is a simple "go forward/backward" drive.
    """
    for w in WHEEL_IDS:
        p.setJointMotorControl2(
            bodyUniqueId=husky_id,
            jointIndex=w,
            controlMode=p.VELOCITY_CONTROL,
            targetVelocity=target_velocity,
            force=max_force
        )


def create_box(half_extents, mass, position, rgba=(0.9, 0.6, 0.2, 1.0)):
    """Create a dynamic box with given size/mass/position and return its body id."""
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=rgba)
    body_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=position
    )
    # Tuning contact/friction properties for pushing
    p.changeDynamics(body_id, -1,
                     lateralFriction=1.2,
                     rollingFriction=0.001,
                     spinningFriction=0.001,
                     restitution=0.0)
    return body_id


# =========================
# Main simulation script
# =========================
def main():
    # --- Initialize PyBullet and scene ---
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0.0, 0.0, GRAVITY)
    p.loadURDF("plane.urdf")

    # --- Create box to be pushed ---
    box_id = create_box(
        half_extents=BOX_HALF_EXTENTS,
        mass=BOX_MASS,
        position=BOX_START_POS
    )

    # --- Spawn two Huskies ---
    # Husky A (X-direction pusher): placed behind the box and facing +X (yaw = 0)
    husky_a_start_pos = [-3.0, 0.0, 0.05]
    husky_a_yaw = 0.0
    husky_a = p.loadURDF(
        "husky/husky.urdf",
        basePosition=husky_a_start_pos,
        baseOrientation=euler_to_quat(0.0, 0.0, husky_a_yaw)
    )

    # Husky B (Y-direction pusher): placed to the left of the box and facing +Y (yaw = pi/2)
    husky_b_start_pos = [0.0, -3.0, 0.05]
    husky_b_yaw = math.pi / 2.0
    husky_b = p.loadURDF(
        "husky/husky.urdf",
        basePosition=husky_b_start_pos,
        baseOrientation=euler_to_quat(0.0, 0.0, husky_b_yaw)
    )

    # Improve wheel-ground contact friction for both robots
    set_husky_friction(husky_a, lateral_friction=1.0)
    set_husky_friction(husky_b, lateral_friction=1.0)

    # (Optional) Set an initial camera so you see the scene before the loop starts
    set_topdown_camera_follow(box_id)

    # --- Simulation loop ---
    steps = int(SIM_DURATION_SEC * TIMESTEP_HZ)
    try:
        for _ in range(steps):
            # Drive both Huskies forward to push the box
            drive_husky(husky_a, target_velocity=HUSKY_TARGET_VEL, max_force=HUSKY_MAX_FORCE)
            drive_husky(husky_b, target_velocity=HUSKY_TARGET_VEL, max_force=HUSKY_MAX_FORCE)

            # Keep the camera centered over the box (top-down follow)
            set_topdown_camera_follow(box_id)

            # Physics step + real-time sleep to match the GUI refresh
            p.stepSimulation()
            time.sleep(1.0 / TIMESTEP_HZ)

    finally:
        # Always disconnect even if you interrupt the script
        p.disconnect()


if __name__ == "__main__":
    main()