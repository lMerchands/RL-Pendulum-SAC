import numpy as np
import pandas as pd
import pytest

from src.evaluate import main, run_episode, summarize
from src.policies import make_random_policy, pd_policy
import gymnasium as gym
from stable_baselines3 import SAC
from src.policies import model_path


def test_same_seed_gives_same_result():
    assert run_episode(pd_policy, seed=1000) == run_episode(pd_policy, seed=1000)
    random_a = run_episode(make_random_policy([1000, 1]), seed=1000)
    random_b = run_episode(make_random_policy([1000, 1]), seed=1000)
    assert random_a == random_b
    assert run_episode(pd_policy, seed=1001) != run_episode(pd_policy, seed=1000)


def test_summary_separates_training_seed_and_episode_spread():
    rows = []
    for training_seed, returns in [(0, [-10.0, -20.0]), (1, [-30.0, -40.0])]:
        for i, value in enumerate(returns):
            rows.append(
                {
                    "policy": "sac",
                    "training_seed": training_seed,
                    "eval_seed": 1000 + i,
                    "episode_return": value,
                    "angle_error_mean_deg": 1.0,
                    "angle_error_last50_deg": 1.0,
                    "frac_within_10deg": 1.0,
                    "time_to_stabilize": 20.0 if training_seed == 0 else np.nan,
                    "success": training_seed == 0,
                    "mean_abs_torque": 1.0,
                }
            )
    summary = summarize(pd.DataFrame(rows)).iloc[0]
    assert summary["n_training_seeds"] == 2
    assert summary["n_episodes_per_seed"] == 2
    assert summary["episode_return_mean"] == pytest.approx(-25.0)
    assert summary["episode_return_std_training_seeds"] == pytest.approx(np.std([-15, -35], ddof=1))
    assert summary["episode_return_std_episodes"] == pytest.approx(np.std([-10, -20, -30, -40]))
    assert summary["success_mean"] == pytest.approx(0.5)
    assert summary["time_to_stabilize_mean"] == pytest.approx(20.0)
    assert summary["n_stabilized_episodes"] == 2


def test_cli_writes_outputs_without_models(tmp_path, capsys):
    results = tmp_path / "results"
    results.mkdir()
    monitor = results / "training_seed0.monitor.csv"
    monitor.write_text('#{"t_start": 0}\nr,l,t\n-1200,200,1\n-800,200,2\n')
    main(["--models-dir", str(tmp_path / "models"), "--results-dir", str(results), "--episodes", "2"])
    for name in ["metrics.csv", "episodes.csv", "comparison.png", "learning_curve.png"]:
        assert (results / name).stat().st_size > 0
    episodes = pd.read_csv(results / "episodes.csv")
    assert list(episodes.groupby("policy")["eval_seed"].apply(list)) == [[1000, 1001]] * 3
    out = capsys.readouterr().out
    assert "| policy |" in out
    assert "stabilized episodes only" in out


def test_cli_evaluates_every_trained_sac_seed(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    env = gym.make("Pendulum-v1")
    for seed in (0, 3):
        SAC("MlpPolicy", env, seed=seed, device="cpu", buffer_size=10).save(model_path(seed, models))
    results = tmp_path / "results"

    main(["--models-dir", str(models), "--results-dir", str(results), "--episodes", "2"])

    episodes = pd.read_csv(results / "episodes.csv")
    sac = episodes[episodes["policy"] == "sac"]
    assert list(sac["training_seed"]) == [0, 0, 3, 3]
    assert list(sac["eval_seed"]) == [1000, 1001, 1000, 1001]
    summary = pd.read_csv(results / "metrics.csv").set_index("policy")
    assert summary.loc["sac", "n_training_seeds"] == 2


@pytest.mark.parametrize("episodes", ["0", "-1"])
def test_cli_rejects_fewer_than_one_episode(tmp_path, capsys, episodes):
    with pytest.raises(SystemExit):
        main(["--results-dir", str(tmp_path), "--episodes", episodes])
    assert "must be at least 1" in capsys.readouterr().err
