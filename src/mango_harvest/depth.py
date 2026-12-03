"""Monocular depth with MiDaS and a two-point metric calibration.

MiDaS predicts *relative inverse depth*: larger values mean closer, but the scale
and shift are unknown and change from frame to frame. We normalise each frame
to [0, 1] and map the median value inside a fruit's box to centimetres with a
linear fit through two reference measurements taken with a tape measure.

This is a proximity cue, not a metric range finder. The mapping only holds
while the scene looks roughly like the calibration scene, because per-frame
min-max normalisation depends on what else is in view. See README "Limitations".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DepthCalibration:
    """Linear map from normalised MiDaS value to distance in cm.

    Two reference points: the normalised depth read at a known near distance and
    at a known far distance. Defaults are the values measured for the project's
    webcam setup (0.95 at 20 cm, 0.78 at 60 cm).
    """

    near_value: float = 0.95
    near_cm: float = 20.0
    far_value: float = 0.78
    far_cm: float = 60.0
    min_cm: float = 10.0
    max_cm: float = 120.0

    def __post_init__(self) -> None:
        if self.near_value == self.far_value:
            raise ValueError("near_value and far_value must differ")

    def to_cm(self, value: float) -> float:
        slope = (self.near_cm - self.far_cm) / (self.near_value - self.far_value)
        cm = self.far_cm + (value - self.far_value) * slope
        return float(np.clip(cm, self.min_cm, self.max_cm))


def roi_depth_value(depth_norm: np.ndarray, box: tuple[int, int, int, int]) -> float | None:
    """Median normalised depth inside a box, or None if the box is empty.

    The median is robust to leaves and background that leak into the box corners.
    """
    x1, y1, x2, y2 = box
    roi = depth_norm[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    return float(np.median(roi))


class MidasDepthEstimator:
    """Thin wrapper around MiDaS-small from torch.hub."""

    def __init__(self, device: str = "cpu", model_type: str = "MiDaS_small") -> None:
        import torch

        self._torch = torch
        self.device = torch.device(device)
        self.model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
        self.model.to(self.device).eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        self.transform = (
            transforms.small_transform if model_type == "MiDaS_small" else transforms.dpt_transform
        )

    def __call__(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return an HxW float32 map in [0, 1], where 1 is the closest point in the frame."""
        torch = self._torch
        batch = self.transform(image_rgb).to(self.device)
        with torch.no_grad():
            pred = self.model(batch)
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=image_rgb.shape[:2], mode="bicubic", align_corners=False
            ).squeeze()
        depth = pred.cpu().numpy().astype(np.float32)
        lo, hi = float(depth.min()), float(depth.max())
        if hi - lo < 1e-6:
            return np.zeros_like(depth)
        return (depth - lo) / (hi - lo)
