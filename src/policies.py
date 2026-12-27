"""Policies compared in the benchmark. A policy maps an observation to a torque action."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
ENV_ID = "Pendulum-v1"
MAX_TORQUE = 2.0
KP = 2.0
KD = 0.5
# Grid-searched on seeds 0-19, disjoint from the evaluation seeds.
TUNED_KP = 10.0
TUNED_KD = 2.0


def make_random_policy(seed):
    """Uniform random torque from a private, seedable generator."""
    rng = np.random.default_rng(seed)

    def policy(obs):
        return rng.uniform(-MAX_TORQUE, MAX_TORQUE, size=1).astype(np.float32)

    return policy


def _pd_torque(obs, kp, kd):
    theta = np.arctan2(obs[1], obs[0])
    torque = -kp * theta - kd * obs[2]
    return np.array([np.clip(torque, -MAX_TORQUE, MAX_TORQUE)], dtype=np.float32)


def pd_policy(obs):
    """Baseline PD around theta = 0 (upright). Too weak to hold it and has no swing-up."""
    return _pd_torque(obs, KP, KD)


def pd_tuned_policy(obs):
    """PD with gains that hold the upright position. It still has no swing-up."""
    return _pd_torque(obs, TUNED_KP, TUNED_KD)


def model_path(seed, models_dir=MODELS_DIR):
    return Path(models_dir) / f"sac_seed{seed}.zip"


def load_sac_policy(seed, models_dir=MODELS_DIR):
    """Load a trained SAC model as a deterministic policy."""
    path = model_path(seed, models_dir)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found: {path}. Train it with: python -m src.train --seeds {seed}"
        )

    from stable_baselines3 import SAC

    model = SAC.load(path, device="cpu")

    def policy(obs):
        return model.predict(obs, deterministic=True)[0]

    return policy
