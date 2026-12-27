"""Per-episode metrics. The optimum is theta = 0 rad (upright, measured from the vertical)."""

import numpy as np

TOLERANCE_DEG = 10.0
LAST_STEPS = 50
# 0-based step: stabilizing at or before it leaves at least 50 of 200 steps upright.
SUCCESS_STEP = 150


def wrap_angle(theta):
    """Wrap radians to [-pi, pi)."""
    return (np.asarray(theta) + np.pi) % (2 * np.pi) - np.pi


def angle_error_deg(theta):
    return np.abs(np.rad2deg(wrap_angle(theta)))


def time_to_stabilize(errors_deg):
    """First 0-based step from which the error stays within tolerance to the end, else None."""
    outside = np.flatnonzero(np.asarray(errors_deg) > TOLERANCE_DEG)
    first = 0 if outside.size == 0 else int(outside[-1]) + 1
    return first if first < len(errors_deg) else None


def episode_metrics(angles, torques, rewards):
    """Metrics from the angle (rad), applied torque and reward of every step."""
    errors = angle_error_deg(angles)
    stabilized_at = time_to_stabilize(errors)
    return {
        "episode_return": float(np.sum(rewards)),
        "angle_error_mean_deg": float(errors.mean()),
        "angle_error_last50_deg": float(errors[-LAST_STEPS:].mean()),
        "frac_within_10deg": float(np.mean(errors <= TOLERANCE_DEG)),
        "time_to_stabilize": stabilized_at,
        "success": stabilized_at is not None and stabilized_at <= SUCCESS_STEP,
        "mean_abs_torque": float(np.mean(np.abs(torques))),
    }
