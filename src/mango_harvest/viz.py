"""HUD overlay drawing for the pipeline output."""

from __future__ import annotations

import cv2
import numpy as np

from .pipeline import FrameResult

GREEN, RED, GREY = (0, 220, 0), (0, 0, 240), (160, 160, 160)
CYAN, ORANGE, YELLOW = (255, 255, 0), (255, 140, 0), (0, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_hud(frame: np.ndarray, res: FrameResult, fps: float | None = None) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    for s in res.stems:
        cv2.rectangle(out, (s.x1, s.y1), (s.x2, s.y2), ORANGE, 1)

    for f in res.fruits:
        color = GREY if f.is_ripe is None else (GREEN if f.is_ripe else RED)
        label = "?" if f.is_ripe is None else ("RIPE" if f.is_ripe else "NOT RIPE")
        b = f.box
        cv2.rectangle(out, (b.x1, b.y1), (b.x2, b.y2), color, 2)
        cv2.putText(
            out,
            f"{label} {f.ripeness_conf:.0%} | {f.distance_cm:.0f}cm",
            (b.x1, max(18, b.y1 - 8)),
            FONT,
            0.5,
            color,
            2,
        )
        if f.stem is not None:
            cut = f.stem.center
            cv2.circle(out, cut, 6, YELLOW, -1)
            cv2.putText(out, "CUT", (cut[0] + 8, cut[1]), FONT, 0.45, YELLOW, 2)

    if res.target is not None and res.guidance is not None:
        tc = res.target.box.center
        cv2.drawMarker(out, tc, YELLOW, cv2.MARKER_CROSS, 20, 2)
        cv2.line(out, (w // 2, h // 2), tc, CYAN, 1)
        cv2.rectangle(out, (10, h - 60), (w - 10, h - 10), (0, 0, 0), -1)
        g = res.guidance
        cv2.putText(out, f"NAV: {g.describe()}", (20, h - 36), FONT, 0.52, YELLOW, 2)
        cv2.putText(
            out,
            f"dX={g.dx}px  dY={g.dy}px  dist={g.distance_cm:.0f}cm  track={res.target.track_id}",
            (20, h - 18),
            FONT,
            0.45,
            (210, 210, 210),
            1,
        )
        if g.ready_to_cut:
            cv2.rectangle(out, (10, 10), (300, 52), (0, 0, 200), -1)
            cv2.putText(out, "READY TO HARVEST", (22, 40), FONT, 0.75, (255, 255, 255), 2)

    if fps is not None:
        cv2.putText(out, f"FPS {fps:.1f}", (w - 100, 28), FONT, 0.6, GREEN, 2)
    return out


def depth_colormap(depth: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
