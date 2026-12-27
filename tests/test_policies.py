import numpy as np
import pytest
from stable_baselines3 import SAC

import gymnasium as gym

from src.policies import load_sac_policy, make_random_policy, model_path, pd_policy, pd_tuned_policy


def obs(theta, theta_dot=0.0):
    return np.array([np.cos(theta), np.sin(theta), theta_dot], dtype=np.float32)


def test_pd_torque_follows_gains():
    action = pd_policy(obs(0.2, 0.4))
    assert action.shape == (1,)
    assert action.dtype == np.float32
    assert action[0] == pytest.approx(-2.0 * 0.2 - 0.5 * 0.4, abs=1e-6)


@pytest.mark.parametrize("theta, expected", [(3.0, -2.0), (-3.0, 2.0)])
def test_pd_torque_is_clipped(theta, expected):
    assert pd_policy(obs(theta))[0] == expected


def test_random_policy_is_seedable_and_bounded():
    first, second = make_random_policy(7), make_random_policy(7)
    a = np.array([first(obs(0)) for _ in range(50)])
    b = np.array([second(obs(0)) for _ in range(50)])
    np.testing.assert_array_equal(a, b)
    assert a.shape == (50, 1)
    assert a.dtype == np.float32
    assert np.all(np.abs(a) <= 2.0)
    assert not np.array_equal(a[0], make_random_policy(8)(obs(0)))


def test_missing_sac_model_names_train_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.train --seeds 3"):
        load_sac_policy(3, tmp_path)


def test_sac_policy_is_deterministic(tmp_path):
    env = gym.make("Pendulum-v1")
    SAC("MlpPolicy", env, seed=0, device="cpu", buffer_size=10).save(model_path(0, tmp_path))
    policy = load_sac_policy(0, tmp_path)
    first = policy(obs(1.0))
    assert first.shape == (1,)
    np.testing.assert_array_equal(first, policy(obs(1.0)))


def test_tuned_pd_uses_stabilizing_gains():
    action = pd_tuned_policy(obs(0.05, 0.1))
    assert action[0] == pytest.approx(-10.0 * 0.05 - 2.0 * 0.1, abs=1e-6)


@pytest.mark.parametrize("policy, holds", [(pd_policy, False), (pd_tuned_policy, True)])
def test_only_tuned_pd_holds_the_upright_position(policy, holds):
    env = gym.make("Pendulum-v1").unwrapped
    env.reset(seed=0)
    env.state = np.array([np.deg2rad(5), 0.0])
    observation = obs(env.state[0])
    for _ in range(200):
        observation = env.step(policy(observation))[0]
    assert (abs(observation[1]) < 0.1 and observation[0] > 0) == holds
