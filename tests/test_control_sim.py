"""Tests for size ranging, controllers and the closed-loop simulator."""

import math

import numpy as np
import pytest

from mango_harvest.control import BangBangController, Observation, PIDController
from mango_harvest.depth import SizeRanging
from mango_harvest.geometry import Box
from mango_harvest.sim import CameraModel, Dynamics, SensorNoise, run_episode

CAM = CameraModel()
PERFECT = SensorNoise(centre_jitter_frac=0, log_size_std=0, miss_prob=0, range_method="perfect")
CALM = Dynamics(wind_std_mps=0.0)


# ---------- size ranging ----------
def test_size_ranging_inverts_the_pinhole_model():
    r = SizeRanging.from_fov(640, 70.0, fruit_width_m=0.075)
    true_d = 0.40
    box_w = r.focal_px * 0.075 / true_d
    assert r.distance_m(box_w) == pytest.approx(true_d)


def test_size_ranging_rejects_tiny_and_border_boxes():
    r = SizeRanging(focal_px=450)
    assert r.distance_m(2) is None
    assert r.box_touches_border((0, 100, 50, 150), (640, 480))
    assert not r.box_touches_border((100, 100, 150, 150), (640, 480))


# ---------- controllers ----------
def _obs(cx: int, cy: int, d: float) -> Observation:
    return Observation(Box(cx - 20, cy - 25, cx + 20, cy + 25), d, (640, 480))


@pytest.mark.parametrize("ctl", [BangBangController(), PIDController(focal_px=CAM.focal_px)])
def test_controllers_turn_toward_target(ctl):
    right_low = ctl.step(_obs(500, 400, 1.0), 0.1)
    assert right_low.yaw_rate < 0  # turn right
    assert right_low.vz < 0  # descend
    ctl.reset()
    left_high = ctl.step(_obs(100, 60, 1.0), 0.1)
    assert left_high.yaw_rate > 0 and left_high.vz > 0


@pytest.mark.parametrize("ctl", [BangBangController(), PIDController(focal_px=CAM.focal_px)])
def test_ready_needs_confirmation_and_resets_on_loss(ctl):
    centred_close = _obs(320, 240, 0.2)
    assert not ctl.step(centred_close, 0.1).ready
    assert not ctl.step(centred_close, 0.1).ready
    assert ctl.step(centred_close, 0.1).ready  # third consecutive frame
    ctl.reset()
    ctl.step(centred_close, 0.1)
    ctl.step(None, 0.1)  # target lost: confirmation restarts
    ctl.step(centred_close, 0.1)
    assert not ctl.step(centred_close, 0.1).ready


def test_pid_does_not_charge_forward_while_misaligned():
    ctl = PIDController(focal_px=CAM.focal_px)
    aligned = ctl.step(_obs(320, 240, 1.5), 0.1).vx
    ctl.reset()
    misaligned = ctl.step(_obs(600, 240, 1.5), 0.1).vx  # ~28 degrees off-axis
    assert aligned > 0.2
    assert misaligned == pytest.approx(0.0)


def test_controllers_hover_without_observation():
    for ctl in (BangBangController(), PIDController(focal_px=CAM.focal_px)):
        cmd = ctl.step(None, 0.1)
        assert (cmd.vx, cmd.vz, cmd.yaw_rate, cmd.ready) == (0, 0, 0, False)


# ---------- simulator ----------
@pytest.mark.parametrize("make", [BangBangController, lambda: PIDController(focal_px=CAM.focal_px)])
def test_perfect_sensing_in_calm_air_succeeds(make):
    rng = np.random.default_rng(0)
    ctl = make()
    outcomes = [run_episode(ctl, PERFECT, rng, dyn=CALM).outcome for _ in range(20)]
    assert outcomes.count("success") >= 19


def test_simulator_is_deterministic_for_a_seed():
    def run():
        rng = np.random.default_rng(42)
        return [run_episode(BangBangController(), SensorNoise(), rng).time_s for _ in range(5)]

    assert run() == run()


def test_trace_records_the_approach():
    r = run_episode(PIDController(focal_px=CAM.focal_px), PERFECT, np.random.default_rng(1), dyn=CALM, keep_trace=True)
    distances = [d for _, d, _, _ in r.trace]
    assert r.outcome == "success"
    assert distances[-1] < distances[0]
    assert math.isclose(r.trace[0][0], 0.0)
