import numpy as np
import pytest

from src.metrics import episode_metrics


def metrics(angles_deg, torques=None, rewards=None):
    n = len(angles_deg)
    return episode_metrics(
        np.deg2rad(angles_deg),
        np.zeros(n) if torques is None else torques,
        np.zeros(n) if rewards is None else rewards,
    )


def test_angle_error_is_wrapped_and_absolute():
    result = metrics([-20.0, 350.0, 370.0, 20.0])
    assert result["angle_error_mean_deg"] == pytest.approx(15.0)


def test_last_50_steps_only():
    result = metrics([90.0] * 150 + [4.0] * 50)
    assert result["angle_error_last50_deg"] == pytest.approx(4.0)
    assert result["angle_error_mean_deg"] == pytest.approx(68.5)
    assert result["frac_within_10deg"] == pytest.approx(0.25)


def test_time_to_stabilize_ignores_temporary_visits():
    result = metrics([5.0] * 10 + [90.0] * 40 + [5.0] * 150)
    assert result["time_to_stabilize"] == 50
    assert result["success"] is True


@pytest.mark.parametrize("first_upright, success", [(150, True), (151, False)])
def test_success_boundary(first_upright, success):
    result = metrics([90.0] * first_upright + [0.0] * (200 - first_upright))
    assert result["time_to_stabilize"] == first_upright
    assert result["success"] is success


def test_never_stabilized():
    result = metrics([0.0] * 199 + [45.0])
    assert result["time_to_stabilize"] is None
    assert result["success"] is False


def test_upright_from_the_start():
    assert metrics([1.0] * 200)["time_to_stabilize"] == 0


def test_torque_and_return():
    result = metrics([0.0] * 4, torques=[-2.0, 2.0, 1.0, -1.0], rewards=[-1.0, -2.0, -3.0, -4.0])
    assert result["mean_abs_torque"] == pytest.approx(1.5)
    assert result["episode_return"] == pytest.approx(-10.0)
