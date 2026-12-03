"""End-to-end perception: detect -> classify ripeness -> estimate distance -> pick a target."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .depth import DepthCalibration, MidasDepthEstimator, roi_depth_value
from .geometry import Box, match_stem
from .guidance import Guidance, compute_guidance
from .ripeness import RipenessClassifier
from .targeting import select_target
from .tracking import DepthTracker


@dataclass
class Fruit:
    box: Box
    track_id: int
    is_ripe: bool | None
    ripeness_conf: float
    distance_cm: float
    stem: Box | None = None


@dataclass
class FrameResult:
    fruits: list[Fruit]
    stems: list[Box]
    depth: np.ndarray
    target: Fruit | None = None
    guidance: Guidance | None = None


@dataclass
class PipelineConfig:
    mango_weights: str = "weights/mango_yolov8.pt"
    ripeness_weights: str = "weights/ripeness_resnet34.pt"
    stem_weights: str | None = "weights/stem_yolov8.pt"
    device: str = "cpu"
    frame_size: tuple[int, int] = (640, 480)
    conf_thresh: float = 0.45
    cut_distance_cm: float = 25.0
    deadzone_px: int = 35
    depth_alpha: float = 0.35
    calibration: DepthCalibration = field(default_factory=DepthCalibration)


class HarvestPipeline:
    def __init__(self, cfg: PipelineConfig) -> None:
        from ultralytics import YOLO

        self.cfg = cfg
        self.mango_detector = YOLO(cfg.mango_weights)
        self.stem_detector = YOLO(cfg.stem_weights) if cfg.stem_weights else None
        self.ripeness = RipenessClassifier(cfg.ripeness_weights, device=cfg.device)
        self.depth = MidasDepthEstimator(device=cfg.device)
        self.tracker = DepthTracker(alpha=cfg.depth_alpha)
        self.locked_track: int | None = None

    def reset(self) -> None:
        """Forget tracks and the target lock (call between unrelated images or flights)."""
        self.tracker = DepthTracker(alpha=self.cfg.depth_alpha)
        self.locked_track = None

    def _detect(self, model, frame: np.ndarray) -> list[Box]:
        w, h = self.cfg.frame_size
        result = model(frame, conf=self.cfg.conf_thresh, verbose=False, device=self.cfg.device)[0]
        boxes = [Box(*map(int, xyxy)).clip(w, h) for xyxy in result.boxes.xyxy.tolist()]
        return [b for b in boxes if b.is_valid()]

    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        """Run the full pipeline on one BGR frame already resized to cfg.frame_size."""
        import cv2

        depth = self.depth(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mango_boxes = self._detect(self.mango_detector, frame_bgr)
        stems = self._detect(self.stem_detector, frame_bgr) if self.stem_detector else []

        raw = [(b, roi_depth_value(depth, b.as_tuple())) for b in mango_boxes]
        raw = [(b, v) for b, v in raw if v is not None]
        tracked = self.tracker.update(raw)

        fruits: list[Fruit] = []
        for (box, _), (track_id, smoothed) in zip(raw, tracked, strict=True):
            crop = frame_bgr[box.y1 : box.y2, box.x1 : box.x2]
            is_ripe, conf = self.ripeness.predict(crop)
            fruits.append(
                Fruit(
                    box=box,
                    track_id=track_id,
                    is_ripe=is_ripe,
                    ripeness_conf=conf,
                    distance_cm=self.cfg.calibration.to_cm(smoothed),
                    stem=match_stem(box, stems) if is_ripe else None,
                )
            )

        result = FrameResult(fruits=fruits, stems=stems, depth=depth)
        # Stay on the locked fruit while it is visible and ripe; otherwise take the nearest ripe one.
        result.target = select_target(fruits, self.locked_track)
        self.locked_track = result.target.track_id if result.target else None
        if result.target is not None:
            result.guidance = compute_guidance(
                result.target.box,
                result.target.distance_cm,
                self.cfg.frame_size,
                cut_distance_cm=self.cfg.cut_distance_cm,
                deadzone_px=self.cfg.deadzone_px,
            )
        return result
