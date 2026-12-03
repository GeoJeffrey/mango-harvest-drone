"""Run the perception pipeline on AirSim camera frames (work in progress, not yet validated).

    python simulation/airsim_source.py          # perception only
    python simulation/airsim_source.py --fly    # closed-loop approach with velocity commands
"""

from __future__ import annotations

import argparse

import airsim
import cv2
import numpy as np

from mango_harvest.guidance import Command
from mango_harvest.pipeline import HarvestPipeline, PipelineConfig
from mango_harvest.viz import draw_hud

CAMERA = "front"
SPEED = 0.5  # m/s per axis
STEP_S = 0.2


def grab_frame(client: airsim.MultirotorClient) -> np.ndarray:
    resp = client.simGetImages([airsim.ImageRequest(CAMERA, airsim.ImageType.Scene, False, False)])[0]
    img = np.frombuffer(resp.image_data_uint8, dtype=np.uint8).reshape(resp.height, resp.width, 3)
    return img.copy()  # BGR


def velocity_from(commands: tuple[Command, ...]) -> tuple[float, float, float, float]:
    """Body-frame (vx, vy, vz, yaw_rate_deg). NED: +z is down."""
    cmds = set(commands)
    vx = SPEED if Command.APPROACH in cmds else 0.0
    vz = SPEED if Command.DESCEND in cmds else (-SPEED if Command.CLIMB in cmds else 0.0)
    yaw = 15.0 if Command.YAW_RIGHT in cmds else (-15.0 if Command.YAW_LEFT in cmds else 0.0)
    return vx, 0.0, vz, yaw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fly", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    pipe = HarvestPipeline(PipelineConfig(device=args.device))
    client = airsim.MultirotorClient()
    client.confirmConnection()
    if args.fly:
        client.enableApiControl(True)
        client.armDisarm(True)
        client.takeoffAsync().join()

    try:
        while True:
            frame = cv2.resize(grab_frame(client), pipe.cfg.frame_size)
            res = pipe.process(frame)
            if args.fly:
                if res.guidance and res.guidance.ready_to_cut:
                    print("[SIM] target reached; hovering")
                    client.hoverAsync().join()
                    break
                vx, vy, vz, yaw = velocity_from(res.guidance.commands) if res.guidance else (0, 0, 0, 0)
                client.moveByVelocityBodyFrameAsync(
                    vx, vy, vz, STEP_S, yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=yaw)
                ).join()
            cv2.imshow("airsim-harvest", draw_hud(frame, res))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()
        if args.fly:
            client.landAsync().join()
            client.armDisarm(False)
            client.enableApiControl(False)


if __name__ == "__main__":
    main()
