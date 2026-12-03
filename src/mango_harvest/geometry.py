"""Bounding-box helpers. Pure Python, no heavy dependencies."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixel coordinates (x1, y1) top-left, (x2, y2) bottom-right."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def center(self) -> tuple[int, int]:
        return (self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2

    def is_valid(self) -> bool:
        return self.x2 > self.x1 and self.y2 > self.y1

    def clip(self, width: int, height: int) -> Box:
        """Clip the box to an image of the given size."""
        return Box(
            max(0, min(self.x1, width - 1)),
            max(0, min(self.y1, height - 1)),
            max(0, min(self.x2, width - 1)),
            max(0, min(self.y2, height - 1)),
        )

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes (0.0 when they do not overlap)."""
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def match_stem(fruit: Box, stems: list[Box], above_px: int = 50, below_px: int = 30) -> Box | None:
    """Pick the stem (peduncle) box most likely attached to `fruit`.

    A candidate must overlap the fruit horizontally and sit in a band around the
    fruit's top edge (from `above_px` above it to `below_px` below it). Among the
    candidates, the one whose centre is horizontally closest to the fruit centre wins.
    """
    fcx, _ = fruit.center
    candidates = [
        s
        for s in stems
        if s.x1 < fruit.x2
        and s.x2 > fruit.x1
        and s.y2 >= fruit.y1 - above_px
        and s.y1 <= fruit.y1 + below_px
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda s: abs(s.center[0] - fcx))
