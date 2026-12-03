"""Ground-truth checks for the MuJoCo scene (skipped when MuJoCo or the datasets aren't available)."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
if not Path("data/splits/ripeness_grouped.csv").exists() or not Path("data/ripeness").exists():
    pytest.skip("ripeness dataset not present", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parents[1] / "simulation"))
from mujoco_orchard import SceneRenderer, build_scene  # noqa: E402


def test_depth_and_identity_ground_truth(tmp_path):
    model, fruit = build_scene(np.random.default_rng(0), tmp_path)
    r = SceneRenderer(model)
    f = fruit[0]
    r.set_pose(f.pos + np.array([-1.0, 0, 0]), 0.0)  # 1 m straight in front of the fruit centre
    _, depth, seg = r.render()
    assert r.geom_name(seg[240, 320]) == f.geom_name
    assert depth[240, 320] == pytest.approx(1.0 - f.width_m / 2, abs=0.01)  # front surface


def test_fruit_labels_are_balanced(tmp_path):
    _, fruit = build_scene(np.random.default_rng(1), tmp_path)
    assert sum(f.ripe for f in fruit) == len(fruit) // 2
