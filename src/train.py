"""Train SAC on Pendulum-v1, one model per seed.

Usage: python -m src.train --seeds 0 1 2 3 4 --timesteps 25000
Several processes may train different seeds in parallel.
"""

import argparse
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

from src.policies import ENV_ID, MODELS_DIR, RESULTS_DIR, model_path

HYPERPARAMETERS = {
    "learning_rate": 3e-4,
    "buffer_size": 50_000,
    "batch_size": 64,
    "tau": 0.005,
    "gamma": 0.99,
    "train_freq": 1,
    "gradient_steps": 1,
}


def train(seed, timesteps, models_dir=MODELS_DIR, results_dir=RESULTS_DIR):
    torch.set_num_threads(1)
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    env = Monitor(gym.make(ENV_ID), str(Path(results_dir) / f"training_seed{seed}.monitor.csv"))
    model = SAC("MlpPolicy", env, seed=seed, device="cpu", **HYPERPARAMETERS)
    model.learn(total_timesteps=timesteps)
    model.save(model_path(seed, models_dir))
    env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--timesteps", type=int, default=25_000)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    for seed in args.seeds:
        print(f"Training seed {seed} for {args.timesteps} steps")
        train(seed, args.timesteps, args.models_dir, args.results_dir)
        print(f"Saved {model_path(seed, args.models_dir)}")


if __name__ == "__main__":
    main()
