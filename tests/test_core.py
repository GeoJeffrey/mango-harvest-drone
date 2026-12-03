"""Unit tests for the model-free logic: geometry, calibration, tracking, guidance, data split."""

from dataclasses import dataclass

import numpy as np
import pytest

from mango_harvest.data_split import grouped_split, source_key
from mango_harvest.depth import DepthCalibration, roi_depth_value
from mango_harvest.geometry import Box, iou, match_stem
from mango_harvest.guidance import Command, compute_guidance
from mango_harvest.targeting import select_target
from mango_harvest.tracking import DepthTracker


# ---------- geometry ----------
def test_iou_identical_and_disjoint():
    a = Box(0, 0, 10, 10)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, Box(20, 20, 30, 30)) == 0.0


def test_iou_half_overlap():
    assert iou(Box(0, 0, 10, 10), Box(5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_clip_keeps_box_inside_frame():
    b = Box(-5, -5, 700, 500).clip(640, 480)
    assert b.as_tuple() == (0, 0, 639, 479)


def test_match_stem_picks_stem_above_fruit():
    fruit = Box(100, 100, 160, 170)
    stem_above = Box(125, 60, 135, 105)
    stem_far = Box(400, 60, 410, 105)
    stem_below = Box(125, 200, 135, 240)
    assert match_stem(fruit, [stem_far, stem_below, stem_above]) == stem_above
    assert match_stem(fruit, [stem_far, stem_below]) is None


# ---------- depth calibration ----------
def test_calibration_hits_reference_points():
    cal = DepthCalibration()
    assert cal.to_cm(0.95) == pytest.approx(20.0)
    assert cal.to_cm(0.78) == pytest.approx(60.0)


def test_calibration_is_monotonic_and_clipped():
    cal = DepthCalibration()
    values = np.linspace(0, 1, 50)
    cms = [cal.to_cm(v) for v in values]
    assert all(a >= b for a, b in zip(cms, cms[1:], strict=False))  # closer (higher value) -> smaller cm
    assert min(cms) >= cal.min_cm and max(cms) <= cal.max_cm


def test_calibration_rejects_degenerate_points():
    with pytest.raises(ValueError):
        DepthCalibration(near_value=0.5, far_value=0.5)


def test_roi_depth_uses_median_and_handles_empty():
    d = np.zeros((10, 10), dtype=np.float32)
    d[2:8, 2:8] = 0.9
    d[2, 2] = 0.0  # outlier pixel
    assert roi_depth_value(d, (2, 2, 8, 8)) == pytest.approx(0.9)
    assert roi_depth_value(d, (5, 5, 5, 5)) is None


# ---------- tracking ----------
def test_tracker_keeps_separate_state_per_fruit():
    """Regression: two fruits must not share one smoothing state."""
    tr = DepthTracker(alpha=0.5)
    near, far = Box(0, 0, 50, 50), Box(300, 300, 350, 350)
    first = tr.update([(near, 0.9), (far, 0.2)])
    second = tr.update([(near, 0.9), (far, 0.2)])
    assert first[0][0] != first[1][0]
    assert second[0][1] == pytest.approx(0.9)
    assert second[1][1] == pytest.approx(0.2)


def test_tracker_smooths_within_a_track():
    tr = DepthTracker(alpha=0.5)
    b = Box(0, 0, 50, 50)
    tr.update([(b, 0.4)])
    [(tid, v)] = tr.update([(Box(2, 0, 52, 50), 0.8)])
    assert tid == 0
    assert v == pytest.approx(0.6)


def test_tracker_drops_stale_tracks():
    tr = DepthTracker(max_misses=1)
    tr.update([(Box(0, 0, 10, 10), 0.5)])
    tr.update([])
    tr.update([])
    [(tid, _)] = tr.update([(Box(0, 0, 10, 10), 0.5)])
    assert tid == 1


# ---------- guidance ----------
def test_guidance_centred_and_in_range_is_ready():
    g = compute_guidance(Box(300, 220, 340, 260), 20, (640, 480), cut_distance_cm=25)
    assert g.ready_to_cut
    assert Command.HOLD in g.commands


def test_guidance_directions():
    g = compute_guidance(Box(500, 400, 560, 460), 80, (640, 480))
    assert Command.YAW_RIGHT in g.commands
    assert Command.DESCEND in g.commands
    assert Command.APPROACH in g.commands
    assert not g.ready_to_cut


def test_guidance_not_ready_when_close_but_off_centre():
    g = compute_guidance(Box(0, 0, 40, 40), 10, (640, 480))
    assert g.in_range and not g.centred and not g.ready_to_cut


# ---------- data split ----------
def test_source_key_strips_roboflow_suffix():
    assert source_key("ripe_healthy_012_jpg.rf.3f9ab2c1.jpg") == "ripe_healthy_012_jpg"
    assert source_key("plain_photo.jpg") == "plain_photo"


def _toy_dataset():
    files = {"ripe": [], "not_ripe": []}
    for cls in files:
        for i in range(40):
            for h in ("aa11", "bb22", "cc33"):  # three augmented copies per source photo
                files[cls].append(f"{cls}_{i:03d}_jpg.rf.{h}.jpg")
    return files


def test_grouped_split_has_no_source_overlap():
    split = grouped_split(_toy_dataset(), seed=0)
    src = {k: {source_key(f) for _, f in v} for k, v in split.items()}
    assert not (src["train"] & src["test"])
    assert not (src["train"] & src["val"])
    assert not (src["val"] & src["test"])
    assert sum(len(v) for v in split.values()) == 240


def test_naive_split_leaks():
    split = grouped_split(_toy_dataset(), seed=0, grouped=False)
    src = {k: {source_key(f) for _, f in v} for k, v in split.items()}
    assert src["train"] & src["test"]


def test_split_is_deterministic():
    assert grouped_split(_toy_dataset(), seed=7) == grouped_split(_toy_dataset(), seed=7)


# ---------- targeting ----------
@dataclass
class _F:
    track_id: int
    is_ripe: bool | None
    distance_cm: float


def test_target_is_nearest_ripe_when_unlocked():
    fruits = [_F(0, True, 50), _F(1, False, 10), _F(2, True, 30)]
    assert select_target(fruits, None).track_id == 2


def test_target_lock_survives_a_closer_fruit():
    """Regression: noisy depth must not make the target flicker between fruit."""
    fruits = [_F(0, True, 31), _F(2, True, 30)]
    assert select_target(fruits, locked_track=0).track_id == 0


def test_target_lock_released_when_track_lost_or_not_ripe():
    assert select_target([_F(2, True, 30)], locked_track=0).track_id == 2
    assert select_target([_F(0, False, 10), _F(2, True, 30)], locked_track=0).track_id == 2
    assert select_target([_F(0, False, 10)], locked_track=0) is None
