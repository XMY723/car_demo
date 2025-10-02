import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure

from env import HuskyFindBoxEnv


def make_env():
    # Use DIRECT mode for speed (render_mode="none")
    return HuskyFindBoxEnv(render_mode="none",
                           timestep_hz=120,
                           max_steps=1200,
                           goal_radius=0.35,
                           stop_speed=0.15)


def main():
    env = DummyVecEnv([make_env])  # simple vectorized wrapper

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        tensorboard_log="./tb_husky_find_box/"
    )

    # Optional: SB3 logger config
    new_logger = configure("./logs_husky_find_box/", ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)

    # Train — adjust total_timesteps as needed
    model.learn(total_timesteps=10_000_000)

    os.makedirs("checkpoints", exist_ok=True)
    model.save("checkpoints/ppo_husky_find_box.zip")
    env.close()
    print("Saved to checkpoints/ppo_husky_find_box.zip")


if __name__ == "__main__":
    main()
