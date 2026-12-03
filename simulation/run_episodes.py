"""Closed-loop approach episodes in AirSim, with ground-truth depth.

STATUS: written against the AirSim Python API but NOT yet run (Unreal Engine 4.27 needs to be
reinstalled on the development machine). Treat as the experiment plan in code form.

Each episode:
  1. teleports the drone to a random pose 0.8-2.5 m in front of a tree listed in --trees,
  2. runs HarvestPipeline + a controller (rule-based or PID) on the front camera at ~10 Hz,
  3. logs, every frame, the target's MiDaS distance, fruit-size distance and the *ground-truth*
     distance (median of AirSim's DepthPlanar image inside the target box),
  4. ends on harvest-ready, collision, lost target or timeout.

Outputs results/airsim_episodes.json with:
  - per-method depth error vs ground truth (MAE, median relative error), across all frames
  - approach outcomes per controller
Ripe-target precision additionally needs per-fruit ripeness ground truth in the scene
(separate fruit actors with ripe/unripe materials and segmentation IDs).

    python simulation/run_episodes.py --trees simulation/trees.json --episodes 50 --controller pid
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import airsim
import cv2
import numpy as np

from mango_harvest.control import BangBangController, Observation, PIDController
from mango_harvest.pipeline import HarvestPipeline, PipelineConfig

CAMERA = "front"
DT = 0.1


def grab(client: airsim.MultirotorClient) -> tuple[np.ndarray, np.ndarray]:
    rgb_resp, depth_resp = client.simGetImages(
        [
            airsim.ImageRequest(CAMERA, airsim.ImageType.Scene, False, False),
            airsim.ImageRequest(CAMERA, airsim.ImageType.DepthPlanar, True, False),
        ]
    )
    rgb = np.frombuffer(rgb_resp.image_data_uint8, np.uint8).reshape(rgb_resp.height, rgb_resp.width, 3)
    depth = airsim.list_to_2d_float_array(depth_resp.image_data_float, depth_resp.width, depth_resp.height)
    return rgb.copy(), depth


def gt_distance_cm(depth_m: np.ndarray, box, frame_size) -> float | None:
    h, w = depth_m.shape
    sx, sy = w / frame_size[0], h / frame_size[1]
    roi = depth_m[int(box.y1 * sy) : int(box.y2 * sy), int(box.x1 * sx) : int(box.x2 * sx)]
    roi = roi[np.isfinite(roi) & (roi > 0)]
    return float(np.median(roi) * 100) if roi.size else None


def random_start(tree: dict, rng: random.Random) -> airsim.Pose:
    d = rng.uniform(0.8, 2.5)
    heading = math.radians(tree.get("approach_heading_deg", 0) + rng.uniform(-30, 30))
    x = tree["x"] - d * math.cos(heading)
    y = tree["y"] - d * math.sin(heading)
    z = tree["z"] + rng.uniform(-0.3, 0.3)  # NED: negative is up
    yaw = heading + math.radians(rng.uniform(-15, 15))
    return airsim.Pose(airsim.Vector3r(x, y, z), airsim.to_quaternion(0, 0, yaw))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", required=True, help='JSON list of {"x","y","z","approach_heading_deg"} in NED metres')
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--controller", choices=["rule", "pid"], default="pid")
    ap.add_argument("--range-method", choices=["midas", "size"], default="midas")
    ap.add_argument("--max-time", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/airsim_episodes.json")
    args = ap.parse_args()

    trees = json.loads(Path(args.trees).read_text())
    rng = random.Random(args.seed)
    cfg = PipelineConfig(device="cuda", range_method=args.range_method, hfov_deg=90.0)  # settings.json FOV
    pipe = HarvestPipeline(cfg)
    focal = (cfg.frame_size[0] / 2) / math.tan(math.radians(cfg.hfov_deg) / 2)
    ctl = PIDController(focal_px=focal) if args.controller == "pid" else BangBangController()

    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    client.takeoffAsync().join()

    episodes, frames = [], []
    try:
        for ep in range(args.episodes):
            client.simSetVehiclePose(random_start(rng.choice(trees), rng), ignore_collision=True)
            client.hoverAsync().join()
            pipe.reset()
            ctl.reset()
            t0, unseen, outcome = time.time(), 0.0, "timeout"
            while time.time() - t0 < args.max_time:
                rgb, depth = grab(client)
                frame = cv2.resize(rgb, cfg.frame_size)
                res = pipe.process(frame)
                obs = None
                if res.target is not None:
                    tgt = res.target
                    gt = gt_distance_cm(depth, tgt.box, cfg.frame_size)
                    frames.append(
                        {"episode": ep, "gt_cm": gt, "midas_cm": tgt.distance_midas_cm, "size_cm": tgt.distance_size_cm}
                    )
                    obs = Observation(tgt.box, tgt.distance_cm / 100, cfg.frame_size)
                unseen = 0.0 if obs else unseen + DT
                if unseen > 2.0:
                    outcome = "lost"
                    break
                if client.simGetCollisionInfo().has_collided:
                    outcome = "collision"
                    break
                cmd = ctl.step(obs, DT)
                if cmd.ready:
                    gt = frames[-1]["gt_cm"] if frames and frames[-1]["episode"] == ep else None
                    outcome = "success" if gt is not None and 10 <= gt <= 30 else "false_trigger"
                    break
                # AirSim body frame: +y right, +z down, yaw rate in deg/s (positive = clockwise).
                client.moveByVelocityBodyFrameAsync(
                    cmd.vx,
                    0.0,
                    -cmd.vz,
                    DT,
                    yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=-math.degrees(cmd.yaw_rate)),
                ).join()
            episodes.append({"episode": ep, "outcome": outcome, "time_s": time.time() - t0})
            print(ep, outcome)
    finally:
        client.hoverAsync().join()
        client.landAsync().join()
        client.armDisarm(False)
        client.enableApiControl(False)

    def err(key: str) -> dict:
        pairs = np.array([(f["gt_cm"], f[key]) for f in frames if f["gt_cm"] and f[key]], dtype=float)
        if not len(pairs):
            return {}
        e = pairs[:, 1] - pairs[:, 0]
        return {
            "n_frames": len(pairs),
            "mae_cm": float(np.abs(e).mean()),
            "median_abs_rel_error": float(np.median(np.abs(e) / pairs[:, 0])),
        }

    outcomes = [e["outcome"] for e in episodes]
    result = {
        "settings": vars(args),
        "outcomes": {o: outcomes.count(o) / len(outcomes) for o in set(outcomes)},
        "depth_error": {"midas": err("midas_cm"), "size": err("size_cm")},
        "episodes": episodes,
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
