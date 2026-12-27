import numpy as np
import pytest
from PIL import Image

from src.demo import Arena, apply_push, main
from src.policies import pd_policy


@pytest.fixture
def arena():
    arena = Arena({"PD": pd_policy, "Zero": lambda obs: np.zeros(1, dtype=np.float32)})
    yield arena
    arena.close()


def states(arena):
    return [runner.env.state.copy() for runner in arena.runners.values()]


def test_reset_gives_every_policy_the_same_state(arena):
    arena.reset(5)
    a, b = states(arena)
    np.testing.assert_array_equal(a, b)
    arena.reset(6)
    assert not np.array_equal(a, states(arena)[0])


def test_step_accumulates_return_past_200_steps(arena):
    arena.reset(0)
    rewards = []
    for _ in range(250):
        before = arena.runners["PD"].total_return
        arena.step()
        rewards.append(arena.runners["PD"].total_return - before)
    assert arena.steps == 250
    assert arena.runners["PD"].total_return == pytest.approx(sum(rewards))
    assert arena.runners["PD"].total_return < 0
    arena.reset(0)
    assert arena.steps == 0
    assert arena.runners["PD"].total_return == 0


def test_push_changes_only_angular_velocity_and_respects_limit():
    np.testing.assert_allclose(apply_push(np.array([0.5, 0.0]), 1, 1.0), [0.5, -1.0])
    np.testing.assert_allclose(apply_push(np.array([0.5, 0.0]), -1, 1.0), [0.5, 1.0])
    assert apply_push(np.array([0.0, 7.5]), -1, 1.0)[1] == 8.0


@pytest.mark.parametrize("direction", [-1, 1])
def test_push_moves_upright_rod_in_the_key_direction_on_screen(arena, direction):
    arena.reset(0)
    runner = arena.runners["Zero"]
    runner.env.state = np.array([0.0, 0.0])
    arena.push(direction)
    for _ in range(4):
        arena.step()
    frame = runner.env.render().astype(int)
    rod = (frame == [204, 77, 77]).all(axis=2)
    rows, cols = np.nonzero(rod)
    assert rows.mean() < 250
    assert np.sign(cols.mean() - 250) == direction


def test_angle_error_is_wrapped(arena):
    arena.runners["PD"].env.state = np.array([2 * np.pi - 0.1, 0.0])
    assert arena.runners["PD"].angle_error_deg == pytest.approx(np.rad2deg(0.1))


def test_missing_model_exits_with_train_command(tmp_path):
    with pytest.raises(SystemExit, match="python -m src.train --seeds 2"):
        main(["--seed-model", "2", "--models-dir", str(tmp_path)])


def test_gif_export(tmp_path):
    from stable_baselines3 import SAC

    import gymnasium as gym

    from src.policies import model_path

    SAC("MlpPolicy", gym.make("Pendulum-v1"), seed=0, device="cpu", buffer_size=10).save(
        model_path(0, tmp_path)
    )
    out = tmp_path / "demo.gif"
    main(["--models-dir", str(tmp_path), "--gif", str(out)])
    assert out.stat().st_size < 5 * 1024 * 1024
    with Image.open(out) as image:
        assert image.n_frames > 50
