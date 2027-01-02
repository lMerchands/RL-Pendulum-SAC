# Pendulum-v1: classic control vs Soft Actor-Critic

How much does learning with SAC improve on a hand-written PD controller when the goal is to
swing a pendulum up and keep it upright (theta = 0 rad)?

![PD (left) and SAC (right) from the same starting state](results/demo.gif)

## Results

100 evaluation episodes of 200 steps, same seeds (1000-1099) for every policy.
SAC: 5 training seeds (25,000 steps each), deterministic actions, 500 episodes in total.

| Policy | Return | Mean angle error | Angle error, last 50 steps | Time within 10 deg | Time to stabilize | Success | Mean abs torque |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random | -1276 ± 293 | 123.2 deg | 122.3 deg | 1.3 % | — | 0 % | 0.99 |
| PD (baseline) | -1207 ± 237 | 129.6 deg | 131.5 deg | 0.1 % | — | 0 % | 1.97 |
| PD tuned | -1017 ± 522 | 109.0 deg | 105.7 deg | 17.1 % | 37.0 ± 43.7 steps* | 21 % | 1.66 |
| **SAC** | **-155 ± 92** | **17.0 deg** | **3.0 deg** | **83.5 %** | **33.0 ± 15.9 steps** | **100 %** | **0.59** |

`±` is the standard deviation across episodes. Between the 5 SAC training seeds, the mean return varies by **± 0.83** (`episode_return_std_training_seeds`). `*` Averaged over the 21 episodes where tuned PD stabilized; 1 step = 0.05 s, so SAC stabilizes in **1.65 s** on average.

### Key gains (SAC vs baselines)

- **vs. PD baseline (`Kp=2, Kd=0.5`):** **+1,051.3 return** (**87.1 %** lower penalty), **70.1 % less torque** (`0.59` vs `1.97`), **100 % vs 0 %** success.
- **vs. PD tuned (`Kp=10, Kd=2`):** **+861.5 return** (**84.7 %** lower penalty), **64.5 % less torque** (`0.59` vs `1.66`), **100 % vs 21 %** success.
- **vs. Random:** **+1,120.5 return** (**87.8 %** lower penalty), **40.7 % less torque** (`0.59` vs `0.99`), **100 % vs 0 %** success.

### Interactive demo rollout (`seed = 1004`, shown in `demo.gif`)

Both policies start hanging nearly straight down (`179.7 deg` error) for 200 steps:

| Policy | Final angle error | Episode return | Stabilized |
| --- | --- | --- | --- |
| PD (baseline) | 179.4 deg | -1487.4 | No |
| PD tuned | 179.4 deg | -1487.4 | No |
| **SAC (`sac_seed0.zip`)** | **3.3 deg** | **-339.5** | **Yes** |

![Comparison](results/comparison.png)

![SAC learning curve](results/learning_curve.png)

Across the 5 training runs (`results/training_seed0..4.monitor.csv`), the average return starts at **-1,231.6** (episode 1; minimum **-1,596.5** at episode 6 / 1,200 steps), crosses and clears the PD baseline rapidly, reaches **-246.8** by **5,000 steps** (episode 25), peaks at **-72.7** (episode 63 / 12,600 steps), and finishes at **-194.3** (episode 125 / 25,000 steps).

## Read this before quoting the numbers

- **The baseline PD (Kp=2, Kd=0.5) cannot even hold the pendulum upright.** Gravity gives
  15·theta and the controller only 3·Kp = 6·theta near the top, so it is unstable.
- **PD tuned (Kp=10, Kd=2)** fixes that. Gains were grid-searched on seeds 0-19, separate from
  the evaluation seeds. It is the fairer comparison.
- **Neither PD has swing-up logic.** The motor cannot lift the pendulum in one push, so a PD
  only succeeds when it starts near the top. A swing-up + PD controller would be a much
  stronger classic baseline and is not included.

## Metrics

| Metric | Definition |
| --- | --- |
| Return | Sum of the environment reward over the episode |
| Angle error | Mean absolute angle from upright, in degrees |
| Time within 10 deg | Share of steps with error of 10 deg or less |
| Time to stabilize | First step from which the error stays within 10 deg to the end |
| Success | Stabilized at step 150 or earlier |
| Mean abs torque | Control effort (maximum 2.0) |

All metrics, including time to stabilize, are in [`results/metrics.csv`](results/metrics.csv).

## Run it

Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Interactive demo, using the trained weights in `models/`:

```bash
python -m src.demo
```

`Space` pause · `R` new start · hold `←` `→` (or the on-screen buttons) to charge a push, release to apply it to both pendulums · `1` show the random policy · `T` (or the button) switch between original and tuned PD · `Esc` quit.
Add `--tuned-pd` to start with the tuned gains.

Reproduce training, evaluation and tests:

```bash
python -m src.train --seeds 0 1 2 3 4 --timesteps 25000
python -m src.evaluate
python -m pytest
```

## Layout

```
src/         policies, metrics, train, evaluate, demo
tests/       unit tests
models/      trained SAC weights, one per seed
results/     CSV files, plots and GIF
notebooks/   original exploratory notebook
```

The notebook is kept as it was first written; its numbers come from a single run and differ from the table above.

Created by Juan Merchán · [LinkedIn](https://www.linkedin.com/in/juan-merchán-a98987273/)
