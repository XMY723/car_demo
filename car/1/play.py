import time
import numpy as np
import pybullet as p   # 👈 需要导入
from stable_baselines3 import PPO

from env import HuskyFindBoxEnv


def set_topdown_camera(body_id, dist=10.0, pitch=-89.0, yaw=0.0, z=0.5):
    """Set a top-down camera above a body (e.g., box)."""
    (x, y, _), _ = p.getBasePositionAndOrientation(body_id)
    p.resetDebugVisualizerCamera(
        cameraDistance=dist,
        cameraYaw=yaw,
        cameraPitch=pitch,
        cameraTargetPosition=[x, y, z]
    )


def main():
    # Run with GUI so you can see it
    env = HuskyFindBoxEnv(render_mode="human",
                          timestep_hz=120,
                          max_steps=1200,
                          goal_radius=0.35,
                          stop_speed=0.15)

    model = PPO.load("checkpoints/ppo_husky_find_box.zip")

    obs, _ = env.reset()
    ep_reward = 0.0

    # 需要获取 box_id 才能跟随（环境里存着）
    box_id = env.box_id

    for step in range(2000):
        # Deterministic policy for evaluation/visualization
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward

        # ---- 设置俯视相机，跟随 box ----
        set_topdown_camera(box_id, dist=12.0, pitch=-89.0, yaw=0.0, z=0.5)

        # Optional: print debug every 60 steps
        if step % 60 == 0:
            print(f"step={step:4d}  dist={info['distance']:.2f}  "
                  f"speed={info['speed']:.2f}  head_err={info['heading_err']:.2f}  "
                  f"success={info['success']}")

        if terminated or truncated:
            print(f"Episode ended. Success={info['success']}  Return={ep_reward:.2f}")
            time.sleep(1.0)
            ep_reward = 0.0
            obs, _ = env.reset()
            box_id = env.box_id   # 👈 reset 后要重新取新的 box_id

    env.close()


if __name__ == "__main__":
    main()
