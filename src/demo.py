"""PD and SAC side by side, starting from the same state.

Usage: python -m src.demo [--seed-model 0] [--tuned-pd] [--gif PATH]
Keys: Space pause, R new start, hold Left/Right to push, 1 show/hide random,
T original/tuned PD, Esc quit.
"""

import argparse
import functools
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import pygame
from PIL import Image

from src.metrics import TOLERANCE_DEG, angle_error_deg
from src.policies import (
    ENV_ID,
    MAX_TORQUE,
    MODELS_DIR,
    load_sac_policy,
    make_random_policy,
    pd_policy,
    pd_tuned_policy,
)

PUSH_SPEED = 2.0  # rad/s, default strength of apply_push
CHARGE_TIME = 1.5  # seconds of holding to reach full power
FLASH_TIME = 0.5  # seconds the arrow stays after a push
FPS = 20  # real time: the environment step is 0.05 s
GIF_STEPS = 200
GIF_SEED = 1004  # starts hanging, so the swing-up is visible
STABLE_STEPS = 20
TRAIL = 16
HISTORY = 200

# Layout, in pixels
WIDTH = 900
HEIGHT = 684
GIF_HEIGHT = 600
PANEL_Y, PANEL_H = 10, 400
CHART_Y, CHART_H = 420, 170
CONTROLS_Y, CONTROLS_H = 600, 46
PIVOT_Y = 218  # inside a panel
VIEW_Y, VIEW_H = 80, 280  # pendulum drawing area inside a panel
SUPERSAMPLE = 2  # draw the pendulum larger and scale down to smooth the edges

BACKGROUND = (15, 18, 22)
CARD = (24, 28, 34)
GRID = (52, 59, 69)
TEXT = (232, 234, 237)
MUTED = (138, 146, 156)
GREEN = (60, 190, 120)
COLORS = {"PD": "#D85A30", "SAC": "#378ADD", "Random": "#9A9A9A"}
HELP = "Space pause   R new start   Hold Left/Right to push   1 random   T tuned PD   Esc quit"


def apply_push(state, direction, strength=PUSH_SPEED, max_speed=8.0):
    """Return the state after a push. direction: +1 right (clockwise), -1 left.

    Pendulum-v1 renders positive theta counter-clockwise, so a push to the right
    (of an upright rod) lowers the angular velocity.
    """
    theta, theta_dot = state
    return np.array([theta, np.clip(theta_dot - direction * strength, -max_speed, max_speed)])


def push_strength(power):
    """Angular velocity change in rad/s for a charge power between 0 and 1."""
    return 1.0 + 7.0 * power


class Charge:
    """Hold-to-push charge. Times are in seconds and supplied by the caller."""

    def __init__(self):
        self.cancel()

    def cancel(self):
        self.direction = None
        self.source = None
        self.started = 0.0

    def press(self, direction, now, source="key"):
        if self.direction is None:
            self.direction, self.source, self.started = direction, source, now

    def power(self, now):
        if self.direction is None:
            return 0.0
        return min(max((now - self.started) / CHARGE_TIME, 0.0), 1.0)

    def release(self, direction, now, source="key"):
        """Return the power if this releases the active charge, else None."""
        if direction is None or (direction, source) != (self.direction, self.source):
            return None
        power = self.power(now)
        self.cancel()
        return power


class Runner:
    """One policy driving its own pendulum, without the 200-step time limit."""

    def __init__(self, policy):
        self.policy = policy
        self.env = gym.make(ENV_ID).unwrapped
        self.reset(0)

    def reset(self, seed):
        self.obs, _ = self.env.reset(seed=seed)
        self.total_return = 0.0
        self.torque = 0.0
        self.stable_streak = 0
        self.errors = deque([self.angle_error_deg], maxlen=HISTORY)
        self.trail = deque([float(self.env.state[0])], maxlen=TRAIL)

    def step(self):
        action = self.policy(self.obs)
        self.torque = float(np.clip(action[0], -MAX_TORQUE, MAX_TORQUE))
        self.obs, reward, *_ = self.env.step(action)
        self.total_return += float(reward)
        error = self.angle_error_deg
        self.stable_streak = self.stable_streak + 1 if error <= TOLERANCE_DEG else 0
        self.errors.append(error)
        self.trail.append(float(self.env.state[0]))

    def push(self, direction, strength=PUSH_SPEED):
        self.env.state = apply_push(self.env.state, direction, strength)
        theta, theta_dot = self.env.state
        self.obs = np.array([np.cos(theta), np.sin(theta), theta_dot], dtype=np.float32)

    @property
    def angle_error_deg(self):
        return float(angle_error_deg(self.env.state[0]))

    @property
    def is_stable(self):
        return self.stable_streak >= STABLE_STEPS


class Arena:
    """Runners that share starting states and pushes."""

    def __init__(self, policies):
        self.runners = {name: Runner(policy) for name, policy in policies.items()}
        for name, runner in self.runners.items():
            runner.label = name
        self.steps = 0

    def reset(self, seed):
        for runner in self.runners.values():
            runner.reset(seed)
        self.steps = 0

    def step(self):
        for runner in self.runners.values():
            runner.step()
        self.steps += 1

    def push(self, direction, strength=PUSH_SPEED):
        for runner in self.runners.values():
            runner.push(direction, strength)

    def close(self):
        for runner in self.runners.values():
            runner.env.close()


# Geometry. Positive theta is counter-clockwise on screen and 0 is upright.


def tip_position(theta, center, length):
    return center[0] - length * np.sin(theta), center[1] - length * np.cos(theta)


def push_tangent(theta, direction):
    """Unit vector of the tip motion caused by a push (+1 right, -1 left, when upright)."""
    return direction * np.cos(theta), -direction * np.sin(theta)


def torque_bar_rect(torque, center_x, y, half_width, height):
    """Filled part of the torque bar. Positive torque is counter-clockwise: it extends left."""
    length = round(half_width * min(abs(torque) / MAX_TORQUE, 1.0))
    return (center_x - length if torque > 0 else center_x, y, length, height)


def scene_size(controls):
    return WIDTH, HEIGHT if controls else GIF_HEIGHT


def button_rects():
    """On-screen push buttons, keyed by push direction."""
    return {
        -1: pygame.Rect(10, CONTROLS_Y, 230, CONTROLS_H),
        1: pygame.Rect(WIDTH - 240, CONTROLS_Y, 230, CONTROLS_H),
    }


def tuned_button_rect():
    return pygame.Rect(WIDTH - 180, HEIGHT - 32, 170, 26)


# Drawing


@functools.lru_cache(maxsize=None)
def _font(size):
    pygame.font.init()
    pygame.register_quit(_font.cache_clear)
    return pygame.font.Font(None, size)


def _text(surface, text, size, color, **anchor):
    image = _font(size).render(text, True, color)
    rect = image.get_rect(**anchor)
    surface.blit(image, rect)
    return rect


def _mix(start, end, amount):
    return pygame.Color(start).lerp(pygame.Color(end), amount)


def _draw_arrow(surface, color, start, direction, length, width):
    start, direction = np.array(start, dtype=float), np.array(direction, dtype=float)
    normal = np.array([-direction[1], direction[0]])
    neck = start + direction * length
    pygame.draw.polygon(surface, color, [
        start + normal * width / 2,
        neck + normal * width / 2,
        neck + normal * width * 1.6,
        neck + direction * width * 2.2,
        neck - normal * width * 1.6,
        neck - normal * width / 2,
        start - normal * width / 2,
    ])


def _draw_pendulum(width, runner, color, charge, flash):
    """Track, target, trail, rod and push indicators of one runner."""
    s = SUPERSAMPLE
    view = pygame.Surface((width * s, VIEW_H * s))
    view.fill(CARD)
    center = np.array([width / 2, PIVOT_Y - VIEW_Y]) * s
    length = (112 if width >= 400 else 94) * s

    wedge = [center] + [
        tip_position(angle, center, length + 16 * s)
        for angle in np.radians(np.linspace(-TOLERANCE_DEG, TOLERANCE_DEG, 9))
    ]
    pygame.draw.polygon(view, _mix(CARD, GREEN, 0.25), wedge)
    for start in range(0, 360, 10):
        pygame.draw.line(
            view, GRID,
            tip_position(np.radians(start), center, length),
            tip_position(np.radians(start + 5), center, length),
            2 * s,
        )

    trail = list(runner.trail)[:-1]
    for age, theta in enumerate(trail):
        fade = (age + 1) / (len(trail) + 1)
        pygame.draw.circle(
            view, _mix(CARD, color, 0.6 * fade),
            tip_position(theta, center, length), (3 + 7 * fade) * s,
        )

    theta = float(runner.env.state[0])
    tip = np.array(tip_position(theta, center, length))
    side = np.array([np.cos(theta), -np.sin(theta)]) * 4 * s
    pygame.draw.polygon(view, color, [center + side, tip + side, tip - side, center - side])
    pygame.draw.circle(view, color, tip, 13 * s)
    pygame.draw.circle(view, TEXT, center, 6 * s)

    push = charge or flash
    if push:
        direction, power = push
        along = np.array(push_tangent(theta, direction))
        if charge:
            angles = np.linspace(0, 2 * np.pi, 49)
            ring = [tip_position(angle, tip, 19 * s) for angle in angles]
            pygame.draw.lines(view, GRID, True, ring, 3 * s)
            filled = ring[: int(round(power * 48)) + 1]
            for first, second in zip(filled, filled[1:]):
                pygame.draw.line(view, TEXT, first, second, 4 * s)
        _draw_arrow(view, TEXT, tip + along * 22 * s, along, (6 + 22 * power) * s, (3 + 4 * power) * s)

    return pygame.transform.smoothscale(view, (width, VIEW_H))


def _draw_panel(surface, rect, name, runner, charge, flash):
    color = pygame.Color(COLORS.get(name, COLORS["Random"]))
    pygame.draw.rect(surface, CARD, rect, border_radius=10)
    surface.blit(_draw_pendulum(rect.w, runner, color, charge, flash), (rect.x, rect.y + VIEW_Y))

    title = _text(surface, runner.label, 38, TEXT, topleft=(rect.x + 16, rect.y + 14))
    pygame.draw.rect(surface, color, (rect.x + 16, title.bottom + 3, title.w, 3))
    if runner.is_stable:
        badge = pygame.Rect(0, 0, 70, 24)
        badge.topright = (rect.right - 14, rect.y + 16)
        pygame.draw.rect(surface, GREEN, badge, border_radius=12)
        _text(surface, "Stable", 22, BACKGROUND, center=badge.center)

    _text(surface, f"error {runner.angle_error_deg:.1f} deg", 23, MUTED,
          topleft=(rect.x + 16, rect.y + 58))
    _text(surface, f"return {runner.total_return:.1f}", 23, MUTED,
          topright=(rect.right - 14, rect.y + 58))

    half = (rect.w - 60) // 2
    _text(surface, f"torque {runner.torque:+.2f}", 21, MUTED, center=(rect.centerx, rect.y + 366))
    bar = pygame.Rect(rect.centerx - half, rect.y + 378, 2 * half, 10)
    pygame.draw.rect(surface, GRID, bar, border_radius=3)
    pygame.draw.rect(surface, color, torque_bar_rect(runner.torque, rect.centerx, bar.y, half, bar.h))
    pygame.draw.line(surface, TEXT, (rect.centerx, bar.y - 3), (rect.centerx, bar.bottom + 2), 2)


def _draw_chart(surface, runners):
    card = pygame.Rect(8, CHART_Y, WIDTH - 16, CHART_H)
    pygame.draw.rect(surface, CARD, card, border_radius=10)
    _text(surface, f"Angle error (deg), last {HISTORY} steps", 23, MUTED,
          topleft=(card.x + 14, card.y + 10))

    plot = pygame.Rect(card.x + 46, card.y + 36, card.w - 62, card.h - 48)
    for value in (0, 90, 180):
        y = plot.bottom - plot.h * value / 180
        pygame.draw.line(surface, GRID, (plot.x, y), (plot.right, y))
        _text(surface, str(value), 20, MUTED, midright=(plot.x - 8, y))

    legend_x = card.right - 16
    for name, runner in reversed(list(runners.items())):
        color = pygame.Color(COLORS.get(name, COLORS["Random"]))
        label = _text(surface, runner.label, 22, TEXT, topright=(legend_x, card.y + 10))
        pygame.draw.rect(surface, color, (label.x - 20, label.centery - 2, 14, 4))
        legend_x = label.x - 34
        points = [
            (plot.x + plot.w * i / (HISTORY - 1), plot.bottom - plot.h * error / 180)
            for i, error in enumerate(runner.errors)
        ]
        if len(points) > 1:
            pygame.draw.lines(surface, color, False, points, 2)


def _draw_controls(surface, charge, paused, tuned):
    toggle = tuned_button_rect()
    pygame.draw.rect(surface, GRID if tuned else CARD, toggle, border_radius=6)
    pygame.draw.rect(surface, TEXT if tuned else GRID, toggle, 2, border_radius=6)
    _text(surface, "Use original PD (T)" if tuned else "Use tuned PD (T)", 21, TEXT, center=toggle.center)

    for direction, rect in button_rects().items():
        active = charge is not None and charge[0] == direction
        pygame.draw.rect(surface, GRID if active else CARD, rect, border_radius=8)
        pygame.draw.rect(surface, TEXT if active else GRID, rect, 2, border_radius=8)
        side = "left" if direction < 0 else "right"
        _text(surface, f"Hold to push {side}", 25, TEXT, center=rect.center)

    bar = pygame.Rect(260, CONTROLS_Y + 26, WIDTH - 520, 12)
    pygame.draw.rect(surface, GRID, bar, border_radius=6)
    label = "Push power"
    if charge:
        power = charge[1]
        label = f"Push power {power:.0%}"
        fill = (bar.x, bar.y, round(bar.w * power), bar.h)
        pygame.draw.rect(surface, _mix(GREEN, COLORS["PD"], power), fill, border_radius=6)
    _text(surface, label, 23, TEXT if charge else MUTED, center=(bar.centerx, CONTROLS_Y + 11))

    help_rect = _text(surface, HELP, 21, MUTED, midleft=(14, HEIGHT - 18))
    if paused:
        _text(surface, "[paused]", 24, TEXT, midleft=(help_rect.right + 24, help_rect.centery))


def draw_scene(surface, runners, *, charge=None, flash=None, controls=False, paused=False, tuned=False):
    """Draw the window or a GIF frame. charge and flash are (direction, power) or None."""
    surface.fill(BACKGROUND)
    width = WIDTH // len(runners)
    for i, (name, runner) in enumerate(runners.items()):
        rect = pygame.Rect(i * width + 8, PANEL_Y, width - 16, PANEL_H)
        _draw_panel(surface, rect, name, runner, charge, flash)
    _draw_chart(surface, runners)
    if controls:
        _draw_controls(surface, charge, paused, tuned)


def render_frame(runners):
    """Render a GIF frame offscreen, without a window."""
    surface = pygame.Surface(scene_size(controls=False))
    draw_scene(surface, runners)
    return Image.frombytes("RGB", surface.get_size(), pygame.image.tobytes(surface, "RGB"))


def export_gif(arena, path, seed):
    arena.reset(seed)
    frames = [render_frame(arena.runners)]
    for step in range(1, GIF_STEPS + 1):
        arena.step()
        if step % 2 == 0:
            frames.append(render_frame(arena.runners))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path, format="GIF", save_all=True, append_images=frames[1:],
        duration=2000 // FPS, loop=0, optimize=True,
    )


class Demo:
    """State of the interactive window: input handling and what to draw."""

    KEY_DIRECTIONS = {pygame.K_LEFT: -1, pygame.K_RIGHT: 1}

    def __init__(self, arena, seed, tuned=False):
        self.arena = arena
        self.tuned = tuned
        self.seed = seed
        self.paused = False
        self.show_random = False
        self.charge = Charge()
        self._flash = None  # (direction, power, end time)
        arena.reset(seed)

    def handle_events(self, events, now):
        """Apply a batch of pygame events. Return False to quit."""
        # SDL releases held keys before reporting a focus loss, so cancel first.
        if any(event.type == pygame.WINDOWFOCUSLOST for event in events):
            self.charge.cancel()
        for event in events:
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                self._key_down(event.key, now)
            elif event.type == pygame.KEYUP and event.key in self.KEY_DIRECTIONS:
                self._release(self.KEY_DIRECTIONS[event.key], now, "key")
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if tuned_button_rect().collidepoint(event.pos):
                    self._toggle_tuned()
                for direction, rect in button_rects().items():
                    if rect.collidepoint(event.pos):
                        self._press(direction, now, "mouse")
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self._release(self.charge.direction, now, "mouse")
        return True

    def _toggle_tuned(self):
        """Swap the PD gains and restart from the same state, so both runs compare."""
        self.tuned = not self.tuned
        runner = self.arena.runners["PD"]
        runner.policy = pd_tuned_policy if self.tuned else pd_policy
        runner.label = "PD tuned" if self.tuned else "PD"
        self.charge.cancel()
        self._flash = None
        self.arena.reset(self.seed)

    def _key_down(self, key, now):
        if key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_r:
            self.seed += 1
            self.charge.cancel()
            self._flash = None
            self.arena.reset(self.seed)
        elif key in self.KEY_DIRECTIONS:
            self._press(self.KEY_DIRECTIONS[key], now, "key")
        elif key == pygame.K_t:
            self._toggle_tuned()
        elif key in (pygame.K_1, pygame.K_KP1):
            self.show_random = not self.show_random

    def _press(self, direction, now, source):
        self.charge.press(direction, now, source)
        self._flash = None

    def _release(self, direction, now, source):
        power = self.charge.release(direction, now, source)
        if power is not None:
            self.arena.push(direction, push_strength(power))
            self._flash = (direction, power, now + FLASH_TIME)

    def flash(self, now):
        if self._flash is None or now >= self._flash[2]:
            return None
        return self._flash[:2]

    def tick(self):
        if not self.paused:
            self.arena.step()

    def draw(self, surface, now):
        visible = {
            name: runner for name, runner in self.arena.runners.items()
            if self.show_random or name != "Random"
        }
        charge = None
        if self.charge.direction is not None:
            charge = (self.charge.direction, self.charge.power(now))
        draw_scene(
            surface, visible,
            charge=charge, flash=self.flash(now), controls=True, paused=self.paused, tuned=self.tuned,
        )


def run_window(arena, seed, tuned=False):
    pygame.init()
    try:
        pygame.display.set_caption("Pendulum-v1: PD vs SAC")
        screen = pygame.display.set_mode(scene_size(controls=True))
        clock = pygame.time.Clock()
        demo = Demo(arena, seed, tuned)
        while demo.handle_events(pygame.event.get(), pygame.time.get_ticks() / 1000):
            demo.tick()
            demo.draw(screen, pygame.time.get_ticks() / 1000)
            pygame.display.flip()
            clock.tick(FPS)
    finally:
        pygame.quit()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed-model", type=int, default=0, help="SAC training seed to load")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--seed", type=int, default=GIF_SEED, help="seed of the starting state")
    parser.add_argument("--tuned-pd", action="store_true", help="use the tuned PD gains")
    parser.add_argument("--gif", type=Path, help="render PD vs SAC to a GIF and exit")
    args = parser.parse_args(argv)

    try:
        sac = load_sac_policy(args.seed_model, args.models_dir)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error

    policies = {"PD": pd_tuned_policy if args.tuned_pd else pd_policy, "SAC": sac}
    if not args.gif:
        policies["Random"] = make_random_policy(args.seed)
    arena = Arena(policies)
    if args.tuned_pd:
        arena.runners["PD"].label = "PD tuned"
    try:
        if args.gif:
            export_gif(arena, args.gif, args.seed)
            print(f"Saved {args.gif}")
        else:
            run_window(arena, args.seed, args.tuned_pd)
    finally:
        arena.close()


if __name__ == "__main__":
    main()
