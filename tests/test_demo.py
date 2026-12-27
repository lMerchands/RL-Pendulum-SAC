import numpy as np
import pygame
import pytest
from PIL import Image

from src.demo import (
    COLORS,
    Arena,
    Charge,
    Demo,
    apply_push,
    button_rects,
    draw_scene,
    main,
    push_strength,
    push_tangent,
    render_frame,
    scene_size,
    tip_position,
    torque_bar_rect,
    tuned_button_rect,
)
from src.policies import pd_policy, pd_tuned_policy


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


def color_pixels(surface, color):
    pixels = pygame.surfarray.array3d(surface).swapaxes(0, 1).astype(int)
    return np.nonzero((pixels == pygame.Color(color)[:3]).all(axis=2))


@pytest.mark.parametrize("direction", [-1, 1])
def test_push_moves_upright_rod_in_the_key_direction_on_screen(arena, direction):
    arena.reset(0)
    runner = arena.runners["Zero"]
    runner.env.state = np.array([0.0, 0.0])
    arena.push(direction)
    for _ in range(4):
        arena.step()
    surface = pygame.Surface(scene_size(controls=False))
    draw_scene(surface, {"Zero": runner})
    rows, cols = color_pixels(surface.subsurface((0, 80, 900, 270)), COLORS["Random"])
    center_x = surface.get_width() / 2
    assert rows.mean() + 80 < 218
    assert np.sign(cols.mean() - center_x) == direction


def test_tip_position_is_counter_clockwise_for_positive_theta():
    assert tip_position(0.0, (100, 100), 50) == pytest.approx((100, 50))
    assert tip_position(np.pi / 2, (100, 100), 50) == pytest.approx((50, 100))


@pytest.mark.parametrize("theta", [0.0, 1.0, np.pi])
@pytest.mark.parametrize("direction", [-1, 1])
def test_push_tangent_follows_the_tip_motion(theta, direction):
    after = tip_position(theta - direction * 1e-4, (0, 0), 1)
    motion = np.subtract(after, tip_position(theta, (0, 0), 1))
    np.testing.assert_allclose(push_tangent(theta, direction), motion / np.linalg.norm(motion), atol=1e-3)


def test_torque_bar_extends_left_for_positive_torque():
    assert torque_bar_rect(2.0, 100, 10, 80, 8) == (20, 10, 80, 8)
    assert torque_bar_rect(-1.0, 100, 10, 80, 8) == (100, 10, 40, 8)
    assert torque_bar_rect(0.0, 100, 10, 80, 8)[2] == 0


def test_runner_records_clipped_torque():
    arena = Arena({"Big": lambda obs: np.array([5.0], dtype=np.float32)})
    arena.reset(0)
    arena.step()
    assert arena.runners["Big"].torque == 2.0
    arena.reset(0)
    assert arena.runners["Big"].torque == 0.0
    arena.close()


def test_stable_after_20_consecutive_steps_within_tolerance(arena):
    arena.reset(0)
    runner = arena.runners["Zero"]
    for _ in range(19):
        runner.env.state = np.array([0.0, 0.0])
        arena.step()
    assert not runner.is_stable
    runner.env.state = np.array([0.0, 0.0])
    arena.step()
    assert runner.is_stable
    runner.env.state = np.array([1.0, 0.0])
    arena.step()
    assert not runner.is_stable


def test_history_and_trail_are_bounded(arena):
    arena.reset(0)
    runner = arena.runners["PD"]
    assert len(runner.errors) == len(runner.trail) == 1
    for _ in range(230):
        arena.step()
    assert len(runner.errors) == 200
    assert len(runner.trail) == 16
    assert runner.trail[-1] == runner.env.state[0]


def test_push_strength_goes_from_1_to_8():
    assert [push_strength(p) for p in (0.0, 0.5, 1.0)] == [1.0, 4.5, 8.0]


def test_charge_grows_for_1_5_seconds_and_releases():
    charge = Charge()
    assert charge.power(3.0) == 0.0
    charge.press(1, now=10.0)
    assert charge.power(10.75) == pytest.approx(0.5)
    assert charge.power(20.0) == 1.0
    assert charge.release(1, now=10.75) == pytest.approx(0.5)
    assert charge.direction is None
    assert charge.release(1, now=11.0) is None


def test_charge_ignores_repeat_other_direction_and_other_source():
    charge = Charge()
    charge.press(1, now=0.0)
    charge.press(1, now=1.0)
    charge.press(-1, now=1.0)
    assert charge.release(-1, now=1.2) is None
    assert charge.release(1, now=1.2, source="mouse") is None
    assert charge.release(1, now=1.5) == 1.0


def key(kind, code):
    return pygame.event.Event(kind, key=code)


@pytest.fixture
def demo(arena):
    return Demo(arena, seed=0)


def speeds(arena):
    return [runner.env.state[1] for runner in arena.runners.values()]


@pytest.mark.parametrize("code, direction", [(pygame.K_LEFT, -1), (pygame.K_RIGHT, 1)])
def test_holding_an_arrow_pushes_every_pendulum_on_release(demo, code, direction):
    demo.arena.runners["PD"].env.state = np.array([np.pi, 0.0])
    demo.arena.runners["Zero"].env.state = np.array([np.pi, 0.0])
    demo.handle_events([key(pygame.KEYDOWN, code)], now=0.0)
    assert speeds(demo.arena) == [0.0, 0.0]
    demo.handle_events([key(pygame.KEYUP, code)], now=0.75)
    assert speeds(demo.arena) == pytest.approx([-direction * 4.5] * 2)
    assert demo.flash(now=0.8) == (direction, pytest.approx(0.5))
    assert demo.flash(now=2.0) is None


@pytest.mark.parametrize("direction", [-1, 1])
def test_holding_an_on_screen_button_pushes_on_release(demo, direction):
    demo.arena.runners["PD"].env.state = np.array([np.pi, 0.0])
    down = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=button_rects()[direction].center)
    up = pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(0, 0))
    demo.handle_events([down], now=0.0)
    assert demo.charge.direction == direction
    demo.handle_events([up], now=1.5)
    assert demo.arena.runners["PD"].env.state[1] == pytest.approx(-direction * 8.0)


def test_losing_focus_cancels_the_charge(demo):
    before = speeds(demo.arena)
    demo.handle_events([key(pygame.KEYDOWN, pygame.K_RIGHT)], now=0.0)
    # SDL releases held keys just before it reports the focus loss.
    events = [key(pygame.KEYUP, pygame.K_RIGHT), pygame.event.Event(pygame.WINDOWFOCUSLOST)]
    demo.handle_events(events, now=1.0)
    assert demo.charge.direction is None
    assert speeds(demo.arena) == before


def test_pause_stops_steps_but_not_pushes(demo):
    demo.handle_events([key(pygame.KEYDOWN, pygame.K_SPACE)], now=0.0)
    demo.tick()
    assert demo.arena.steps == 0
    before = speeds(demo.arena)
    demo.handle_events([key(pygame.KEYDOWN, pygame.K_LEFT)], now=0.0)
    demo.handle_events([key(pygame.KEYUP, pygame.K_LEFT)], now=0.1)
    assert speeds(demo.arena) != before


def test_other_keys_and_quit(demo):
    assert demo.handle_events([key(pygame.KEYDOWN, pygame.K_1)], now=0.0)
    assert demo.show_random
    demo.tick()
    assert demo.handle_events([key(pygame.KEYDOWN, pygame.K_r)], now=0.0)
    assert demo.seed == 1 and demo.arena.steps == 0
    assert not demo.handle_events([key(pygame.KEYDOWN, pygame.K_ESCAPE)], now=0.0)
    assert not demo.handle_events([pygame.event.Event(pygame.QUIT)], now=0.0)


def test_render_frame_is_headless_and_has_no_controls(arena):
    arena.reset(0)
    assert render_frame(arena.runners).size == scene_size(controls=False) == (900, 600)
    width, height = scene_size(controls=True)
    assert width == 900 and height <= 800
    assert all(pygame.Rect(0, 600, width, height - 600).contains(r) for r in button_rects().values())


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
        assert image.size == (900, 600)


def click(position):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=position)


@pytest.mark.parametrize("event", [
    pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t),
    click(tuned_button_rect().center),
])
def test_t_key_and_button_toggle_tuned_pd_from_the_same_start(arena, event):
    demo = Demo(arena, 3)
    start = arena.runners["PD"].env.state.copy()
    demo.tick()

    assert demo.handle_events([event], 0.0)
    runner = arena.runners["PD"]
    assert runner.policy is pd_tuned_policy
    assert runner.label == "PD tuned"
    np.testing.assert_array_equal(runner.env.state, start)
    assert runner.total_return == 0

    demo.handle_events([event], 1.0)
    assert runner.policy is pd_policy
    assert runner.label == "PD"


def test_restart_cancels_a_charge_in_progress(demo):
    demo.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT)], 0.0)
    demo.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r)], 1.0)
    start = states(demo.arena)

    demo.handle_events([pygame.event.Event(pygame.KEYUP, key=pygame.K_LEFT)], 1.5)

    assert demo.charge.direction is None
    np.testing.assert_array_equal(states(demo.arena), start)
