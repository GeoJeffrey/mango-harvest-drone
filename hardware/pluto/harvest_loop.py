"""Vision-guided approach loop for the Pluto drone (EXPERIMENTAL, not flight-validated).

The perception pipeline runs on a laptop that receives the camera feed; guidance
commands are sent to the Pluto flight controller over Wi-Fi.

    python hardware/pluto/harvest_loop.py --source 0            # vision only, no flight
    python hardware/pluto/harvest_loop.py --source 0 --fly      # connect to the drone

Keys: t = take off and engage, l = land, q = quit (always lands first).
When a fruit is centred and in range the drone holds position and lands; there
is no cutting end-effector on the Pluto, so "harvest" is simulated.
"""

from __future__ import annotations

import argparse
import time

import cv2
from plutocontrol import Pluto

from mango_harvest.pipeline import HarvestPipeline, PipelineConfig
from mango_harvest.viz import draw_hud
from pluto_link import apply_guidance, patch_pluto


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--ip", default="192.168.4.1")
    ap.add_argument("--fly", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    pipe = HarvestPipeline(PipelineConfig(device=args.device))
    drone, flying = None, False
    if args.fly:
        patch_pluto()
        drone = Pluto(ip=args.ip, port=23)
        drone.connect()
        time.sleep(1)
        if not drone.connected:
            print("[WARN] drone not reachable; running vision only")
            drone = None

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, pipe.cfg.frame_size)
            res = pipe.process(frame)
            if drone and flying and res.guidance:
                if res.guidance.ready_to_cut:
                    print("[HARVEST] target centred and in range; holding then landing")
                    drone.reset()
                    time.sleep(1)
                    drone.land()
                    flying = False
                else:
                    apply_guidance(drone, res.guidance)
            cv2.imshow("pluto-harvest", draw_hud(frame, res))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("t") and drone and not flying:
                drone.arm()
                time.sleep(1)
                drone.take_off()
                flying = True
            if key == ord("l") and drone:
                drone.land()
                flying = False
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if drone and drone.connected:
            drone.land()
            time.sleep(1)
            drone.disarm()
            drone.disconnect()


if __name__ == "__main__":
    main()
