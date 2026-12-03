# Abandoned approach: stereo depth with two webcams

Before settling on monocular depth (MiDaS), I tried to get metric depth from a pair of USB webcams. This folder keeps those scripts as a record of the decision.

- `capture_calibration_pairs.py` shows chessboard detection live and saves left/right pairs for calibration.
- `stereo_disparity_preview.py` shows an uncalibrated block-matching disparity preview (OpenCV `StereoBM`).

## Why it was dropped

1. **Calibration failed.** In the first calibration attempt the chessboard was not found in any of 26 captured pairs. The printed board, webcam resolution and lighting weren't good enough for reliable corner detection.
2. **No hardware sync.** Two independent USB webcams capture at slightly different moments, so on a moving drone the disparity is corrupted by motion.
3. **Payload and baseline.** A useful baseline for 20–60 cm working distances adds width and weight that a small drone can't carry well.

A single camera plus a learned monocular depth model removed all three problems, at the cost of having only *relative* depth. Calibrating MiDaS against two measured distances recovers an approximate metric scale (see `src/mango_harvest/depth.py`). That trade-off is the main limitation of the current system.
