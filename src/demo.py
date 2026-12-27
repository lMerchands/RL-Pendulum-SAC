"""PD and SAC side by side, starting from the same state.

Usage: python -m src.demo [--seed-model 0] [--tuned-pd] [--gif PATH]
Keys: Space pause, R new start, Left/Right push, 1 show/hide random, Esc quit.
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.metrics import angle_error_deg
from src.policies import ENV_ID, MODELS_DIR, load_sac_policy, make_random_policy, pd_policy, pd_tuned_policy

PUSH_SPEED = 2.0  # rad/s added by one key press
FPS = 20  # real time: the environment step is 0.05 s
GIF_STEPS = 200
GIF_SEED = 1004  # starts hanging, so the swing-up is visible
GIF_PANEL = 250
PANEL = 400
HEADER = 70
FOOTER = 30
HELP = "Space pause   R new start   Left/Right push   1 random   Esc quit"


def apply_push(state, direction, strength=PUSH_SPEED, max_speed=8.0):
    """Return the state after a push. direction: +1 right (clockwise), -1 left.

    Pendulum-v1 renders positive theta counter-clockwise, so a push to the right
    (of an upright rod) lowers the angular velocity.
    """
    theta, theta_dot = state
    return np.array([theta, np.clip(theta_dot - direction * strength, -max_speed, max_speed)])


class Runner:
    """One policy driving its own pendulum, without the 200-step time limit."""

    def __init__(self, policy):
        self.policy = policy
        self.env = gym.make(ENV_ID, render_mode="rgb_array").unwrapped
        self.reset(0)

    def reset(self, seed):
        self.obs, _ = self.env.reset(seed=seed)
        self.total_return = 0.0

    def step(self):
        self.obs, reward, *_ = self.env.step(self.policy(self.obs))
        self.total_return += float(reward)

    def push(self, direction):
        self.env.state = apply_push(self.env.state, direction)
        theta, theta_dot = self.env.state
        self.obs = np.array([np.cos(theta), np.sin(theta), theta_dot], dtype=np.float32)

    @property
    def angle_error_deg(self):
        return float(angle_error_deg(self.env.state[0]))

    def status(self):
        return f"return {self.total_return:8.1f}   error {self.angle_error_deg:5.1f} deg"


class Arena:
    """Runners that share starting states and pushes."""

    def __init__(self, policies):
        self.runners = {name: Runner(policy) for name, policy in policies.items()}
        self.steps = 0

    def reset(self, seed):
        for runner in self.runners.values():
            runner.reset(seed)
        self.steps = 0

    def step(self):
        for runner in self.runners.values():
            runner.step()
        self.steps += 1

    def push(self, direction):
        for runner in self.runners.values():
            runner.push(direction)

    def close(self):
        for runner in self.runners.values():
            runner.env.close()


def gif_frame(arena):
    frame = Image.new("RGB", (GIF_PANEL * len(arena.runners), GIF_PANEL + HEADER), "white")
    draw = ImageDraw.Draw(frame)
    font = ImageFont.load_default(size=13)
    for i, (name, runner) in enumerate(arena.runners.items()):
        x = i * GIF_PANEL
        image = Image.fromarray(runner.env.render()).resize((GIF_PANEL, GIF_PANEL), Image.LANCZOS)
        frame.paste(image, (x, HEADER))
        draw.text((x + 10, 10), name, fill="black", font=ImageFont.load_default(size=20))
        draw.text((x + 10, 42), runner.status(), fill="black", font=font)
    return frame


def export_gif(arena, path, seed):
    arena.reset(seed)
    frames = [gif_frame(arena)]
    for step in range(1, GIF_STEPS + 1):
        arena.step()
        if step % 2 == 0:
            frames.append(gif_frame(arena))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path, format="GIF", save_all=True, append_images=frames[1:],
        duration=2000 // FPS, loop=0, optimize=True,
    )


def run_window(arena, seed):
    import pygame

    pygame.init()
    pygame.display.set_caption("Pendulum-v1: PD vs SAC")
    large, small = pygame.font.Font(None, 34), pygame.font.Font(None, 24)
    clock = pygame.time.Clock()
    show_random, paused, screen = False, False, None
    arena.reset(seed)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return
            if event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_r:
                seed += 1
                arena.reset(seed)
            elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                arena.push(1 if event.key == pygame.K_RIGHT else -1)
            elif event.key in (pygame.K_1, pygame.K_KP1):
                show_random, screen = not show_random, None

        if not paused:
            arena.step()

        visible = [(n, r) for n, r in arena.runners.items() if show_random or n != "Random"]
        if screen is None:
            screen = pygame.display.set_mode((PANEL * len(visible), HEADER + PANEL + FOOTER))
        screen.fill((255, 255, 255))
        for i, (name, runner) in enumerate(visible):
            x = i * PANEL
            surface = pygame.surfarray.make_surface(runner.env.render().swapaxes(0, 1))
            screen.blit(pygame.transform.smoothscale(surface, (PANEL, PANEL)), (x, HEADER))
            screen.blit(large.render(name, True, (0, 0, 0)), (x + 12, 10))
            screen.blit(small.render(runner.status(), True, (0, 0, 0)), (x + 12, 44))
        footer = f"{HELP}{'   [paused]' if paused else ''}"
        screen.blit(small.render(footer, True, (100, 100, 100)), (12, HEADER + PANEL + 6))
        pygame.display.flip()
        clock.tick(FPS)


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
    try:
        if args.gif:
            export_gif(arena, args.gif, args.seed)
            print(f"Saved {args.gif}")
        else:
            run_window(arena, args.seed)
    finally:
        arena.close()


if __name__ == "__main__":
    main()
