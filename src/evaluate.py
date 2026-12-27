"""Evaluate random, PD and every trained SAC seed on the same evaluation seeds.

Usage: python -m src.evaluate
"""

import argparse
import re
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np
import pandas as pd

from src.metrics import episode_metrics
from src.policies import (
    ENV_ID,
    MAX_TORQUE,
    MODELS_DIR,
    RESULTS_DIR,
    load_sac_policy,
    make_random_policy,
    pd_policy,
    pd_tuned_policy,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EPISODE_STEPS = 200
FIRST_EVAL_SEED = 1000
EVAL_EPISODES = 100
POLICIES = ["random", "pd", "pd_tuned", "sac"]
LABELS = {"random": "Random", "pd": "PD", "pd_tuned": "PD tuned", "sac": "SAC"}
METRICS = [
    "episode_return",
    "angle_error_mean_deg",
    "angle_error_last50_deg",
    "frac_within_10deg",
    "time_to_stabilize",
    "success",
    "mean_abs_torque",
]
# Categorical palette slots, assigned in fixed order.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def run_episode(policy, seed):
    env = gym.make(ENV_ID, max_episode_steps=EPISODE_STEPS)
    obs, _ = env.reset(seed=seed)
    angles, torques, rewards = [], [], []
    done = False
    while not done:
        action = policy(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        angles.append(env.unwrapped.state[0])
        torques.append(np.clip(action, -MAX_TORQUE, MAX_TORQUE)[0])
        rewards.append(reward)
        done = terminated or truncated
    env.close()
    return episode_metrics(angles, torques, rewards)


def trained_seeds(models_dir):
    matches = (re.fullmatch(r"sac_seed(\d+)\.zip", p.name) for p in Path(models_dir).glob("*.zip"))
    return sorted(int(m.group(1)) for m in matches if m)


def evaluate_all(models_dir, eval_seeds):
    rows = []

    def add(name, training_seed, policy_for):
        for seed in eval_seeds:
            row = {"policy": name, "training_seed": training_seed, "eval_seed": seed}
            rows.append(row | run_episode(policy_for(seed), seed))

    # The extra entropy keeps the action stream independent from the initial state.
    add("random", None, lambda seed: make_random_policy([seed, 1]))
    add("pd", None, lambda seed: pd_policy)
    add("pd_tuned", None, lambda seed: pd_tuned_policy)
    for training_seed in trained_seeds(models_dir):
        policy = load_sac_policy(training_seed, models_dir)
        add("sac", training_seed, lambda seed: policy)

    episodes = pd.DataFrame(rows)
    episodes["training_seed"] = episodes["training_seed"].astype("Int64")
    episodes["time_to_stabilize"] = episodes["time_to_stabilize"].astype(float)
    return episodes


def summarize(episodes):
    """One row per policy.

    *_mean: mean over episodes (for SAC, the mean of the per-training-seed means).
    *_std_episodes: std over all episodes of the policy.
    *_std_training_seeds: sample std of the per-training-seed means (SAC only).
    time_to_stabilize_* uses stabilized episodes only.
    """
    rows = []
    for name, group in episodes.groupby("policy", sort=False):
        values = group[METRICS].astype(float)
        by_seed = values.groupby(group["training_seed"]).mean()
        row = {
            "policy": name,
            "n_training_seeds": len(by_seed),
            "n_episodes_per_seed": group["eval_seed"].nunique(),
            "n_stabilized_episodes": int(group["time_to_stabilize"].notna().sum()),
        }
        for metric in METRICS:
            row[f"{metric}_mean"] = (by_seed if len(by_seed) else values)[metric].mean()
            row[f"{metric}_std_episodes"] = values[metric].std(ddof=0)
            row[f"{metric}_std_training_seeds"] = by_seed[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def markdown_table(summary):
    columns = [
        ("return", "episode_return", 1, 1),
        ("angle error (deg)", "angle_error_mean_deg", 1, 1),
        ("angle error, last 50 (deg)", "angle_error_last50_deg", 1, 1),
        ("time within 10 deg (%)", "frac_within_10deg", 100, 1),
        ("time to stabilize (steps)", "time_to_stabilize", 1, 1),
        ("success (%)", "success", 100, 1),
        ("mean abs torque", "mean_abs_torque", 1, 2),
    ]
    header = ["policy"] + [title for title, *_ in columns]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for _, row in summary.iterrows():
        cells = [row["policy"]]
        for _, metric, scale, digits in columns:
            mean = row[f"{metric}_mean"]
            if np.isnan(mean):
                cells.append("never")
                continue
            cell = f"{mean * scale:.{digits}f}"
            if metric != "success":
                cell += f" ± {row[f'{metric}_std_episodes'] * scale:.{digits}f}"
            seed_std = row[f"{metric}_std_training_seeds"]
            if not np.isnan(seed_std):
                cell += f" (seeds ± {seed_std * scale:.{digits}f})"
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "`±` is the std across episodes; `seeds ±` is the std of the per-training-seed means. "
        "Time to stabilize is averaged over stabilized episodes only."
    )
    return "\n".join(lines)


def plot_comparison(episodes, path):
    panels = [
        ("Episode return", "episode_return", 1),
        ("Angle error, last 50 steps (deg)", "angle_error_last50_deg", 1),
        ("Time within 10 deg (%)", "frac_within_10deg", 100),
        ("Success rate (%)", "success", 100),
    ]
    names = [name for name in POLICIES if name in set(episodes["policy"])]
    figure, axes = plt.subplots(1, len(panels), figsize=(15, 4))
    for axis, (title, metric, scale) in zip(axes, panels):
        for x, name in enumerate(names):
            group = episodes[episodes["policy"] == name]
            values = group[metric].astype(float) * scale
            spread = values.std(ddof=0) if scale == 1 else None
            axis.bar(x, values.mean(), 0.6, yerr=spread, capsize=4, color=SERIES_COLORS[0], ecolor="#666666")
            seed_means = values.groupby(group["training_seed"]).mean()
            axis.plot([x + 0.18] * len(seed_means), seed_means, "o", color="#191919", markeredgecolor="white")
            axis.annotate(
                f"{values.mean():.1f}", (x - 0.16, values.mean()), ha="center", fontsize=8,
                va="bottom" if values.mean() >= 0 else "top", color="#191919",
            )
        axis.set_xticks(range(len(names)), [LABELS[name] for name in names])
        axis.set_title(title)
        axis.spines[["top", "right"]].set_visible(False)
        axis.margins(y=0.1)
        if scale == 100:
            axis.set_ylim(0, 105)
    figure.suptitle("Bars: mean over episodes. Whiskers: std across episodes. Dots: one SAC training seed each.", fontsize=9, y=0.04)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_learning_curve(results_dir, path):
    logs = sorted(Path(results_dir).glob("training_seed*.monitor.csv"))
    curves = []
    for log in logs:
        data = pd.read_csv(log, skiprows=1)
        if len(data):
            curves.append((log.name.split(".")[0].removeprefix("training_"), data["l"].cumsum(), data["r"]))
    if not curves:
        return
    figure, axis = plt.subplots(figsize=(9, 5))
    for i, (label, steps, returns) in enumerate(curves):
        axis.plot(steps, returns, linewidth=1, alpha=0.7, color=SERIES_COLORS[i % len(SERIES_COLORS)], label=label.replace("seed", "seed "))
    # Episodes have a fixed length, so they align by index across seeds.
    length = min(len(returns) for _, _, returns in curves)
    mean = np.mean([returns[:length] for _, _, returns in curves], axis=0)
    axis.plot(curves[0][1][:length], mean, linewidth=2.5, color="#191919", label="mean")
    axis.set_title("SAC learning curve")
    axis.set_xlabel("Environment steps")
    axis.set_ylabel("Episode return")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--episodes", type=positive_int, default=EVAL_EPISODES)
    args = parser.parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    if not trained_seeds(args.models_dir):
        print(f"No SAC models in {args.models_dir}; train them with: python -m src.train --seeds 0 1 2 3 4")
    episodes = evaluate_all(args.models_dir, range(FIRST_EVAL_SEED, FIRST_EVAL_SEED + args.episodes))
    summary = summarize(episodes)
    episodes.to_csv(args.results_dir / "episodes.csv", index=False)
    summary.to_csv(args.results_dir / "metrics.csv", index=False)
    plot_comparison(episodes, args.results_dir / "comparison.png")
    plot_learning_curve(args.results_dir, args.results_dir / "learning_curve.png")
    print(markdown_table(summary))


if __name__ == "__main__":
    main()
