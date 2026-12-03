"""Minimal IoU tracker so each fruit gets its own smoothed distance.

The original prototype kept a single exponential-moving-average state shared by
every detection, so each fruit's distance was blended with the previous fruit's.
Giving every fruit a track and smoothing per track fixes that.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import Box, iou


@dataclass
class Track:
    track_id: int
    box: Box
    smoothed_value: float
    misses: int = 0


@dataclass
class DepthTracker:
    """Greedy IoU association plus per-track EMA of the normalised depth value."""

    alpha: float = 0.35
    iou_threshold: float = 0.3
    max_misses: int = 5
    _tracks: list[Track] = field(default_factory=list)
    _next_id: int = 0

    def update(self, detections: list[tuple[Box, float]]) -> list[tuple[int, float]]:
        """Associate detections with tracks and return (track_id, smoothed_value) per detection.

        `detections` is a list of (box, raw normalised depth). Output order matches input order.
        """
        unmatched = set(range(len(self._tracks)))
        results: list[tuple[int, float]] = []

        for box, raw in detections:
            best_idx, best_iou = None, self.iou_threshold
            for idx in unmatched:
                score = iou(box, self._tracks[idx].box)
                if score >= best_iou:
                    best_idx, best_iou = idx, score

            if best_idx is None:
                track = Track(self._next_id, box, raw)
                self._next_id += 1
                self._tracks.append(track)
            else:
                unmatched.discard(best_idx)
                track = self._tracks[best_idx]
                track.box = box
                track.misses = 0
                track.smoothed_value = self.alpha * raw + (1 - self.alpha) * track.smoothed_value
            results.append((track.track_id, track.smoothed_value))

        for idx in unmatched:
            self._tracks[idx].misses += 1
        self._tracks = [t for t in self._tracks if t.misses <= self.max_misses]
        return results
