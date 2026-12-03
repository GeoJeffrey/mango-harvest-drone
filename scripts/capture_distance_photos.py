"""Capture webcam photos of a mango at a tape-measured distance, for scripts/eval_distance.py.

Put a mango (hanging, or held at the same height as the camera) in front of the webcam,
measure the camera-to-fruit distance with a tape, then run e.g.:

    python scripts/capture_distance_photos.py --distance-cm 40

Press SPACE to save a photo (take 2-3 per distance, moving the fruit slightly in the frame),
q to quit. Repeat for 20, 30, 40, 60, 80 and 100 cm. Files are named <cm>cm_<n>.jpg.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance-cm", type=int, required=True)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default="data/distance_photos")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    n = len(list(out.glob(f"{args.distance_cm}cm_*.jpg")))
    print(f"distance {args.distance_cm} cm: SPACE = save, q = quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view = frame.copy()
        cv2.putText(view, f"{args.distance_cm} cm  saved: {n}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("capture", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            path = out / f"{args.distance_cm}cm_{n}.jpg"
            cv2.imwrite(str(path), frame)
            n += 1
            print("saved", path)
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
