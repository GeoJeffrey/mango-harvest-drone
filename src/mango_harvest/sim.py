"""Lightweight closed-loop simulator for the final approach to a fruit.

What it models
--------------
* A pinhole camera on a drone that can move forward/back, up/down and yaw.
* First-order velocity response (the drone doesn't change speed instantly) and wind gusts.
* Perception through noise models: box-centre jitter, box-size error and per-frame misses
  (parameterised from the real detector on held-out data, see results/detector_noise.json),
  and a distance estimate from either calibrated MiDaS (relative error, temporally correlated)
  or the fruit-size method (error from box-size noise and unknown true fruit width).

What it does not model
----------------------
Rendering, leaves and occlusion, multiple fruit, rotor aerodynamics, or contact with the
branch. It evaluates the *controller and ranging logic* under realistic sensing noise; it is
not a substitute for AirSim or hardware tests.

Frames: world x forward (initial heading), y left, z up. The fruit sits at the origin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .control import Observation, VelocityCommand
from .geometry import Box


@dataclass(frozen=True)
class CameraModel:
    width: int = 640
    height: int = 480
    hfov_deg: float = 70.0

    @property
    def focal_px(self) -> float:
        return (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)


@dataclass(frozen=True)
class SensorNoise:
    """Defaults: detector values measured on the held-out test split (conf 0.45)."""

    centre_jitter_frac: float = 0.062  # std of centre error / box size
    log_size_std: float = 0.137  # std of log(predicted width / true width)
    miss_prob: float = 0.31  # per-frame probability the target is not detected
    range_method: str = "midas"  # "midas" | "size" | "perfect"
    midas_rel_std: float = 0.25  # ASSUMED: std of log-distance error of calibrated MiDaS
    midas_corr: float = 0.9  # frame-to-frame correlation of the MiDaS error (scene-driven, slow)
    ema_alpha: float = 0.35  # smoothing applied to the distance estimate (as in the tracker)
    fruit_width_mean_m: float = 0.075
    fruit_width_std_m: float = 0.008  # mango-to-mango width variation


@dataclass(frozen=True)
class Dynamics:
    tau_s: float = 0.3  # velocity response time constant
    wind_std_mps: float = 0.04  # std of the gust velocity (lateral and vertical)
    wind_corr_s: float = 2.0  # gust correlation time


@dataclass(frozen=True)
class EpisodeConfig:
    dt: float = 0.1  # 10 Hz perception/control
    max_time_s: float = 40.0
    lost_after_s: float = 2.0  # give up if the target is unseen this long
    collision_m: float = 0.08  # closer than this along the camera axis = hit the fruit
    success_range_m: tuple[float, float] = (0.10, 0.30)  # true distance accepted at trigger
    success_offset_m: float = 0.04  # max lateral / vertical offset of the fruit from the optical axis
    start_distance_m: tuple[float, float] = (0.8, 2.5)
    start_bearing_deg: float = 20.0  # max initial angular offset of the fruit (horizontal)
    start_elevation_deg: float = 15.0
    fruit_height_ratio: float = 1.3  # mango box height / width


@dataclass
class EpisodeResult:
    outcome: str  # success | false_trigger | collision | lost | timeout
    time_s: float
    final_distance_m: float
    final_offset_m: float
    path_length_m: float
    distance_error_at_trigger: float | None = None  # estimate - truth, metres
    trace: list[tuple[float, float, float, float]] = field(default_factory=list)  # t, dist, lat, vert


def _project(
    rel_cam: np.ndarray, fruit_w: float, fruit_h: float, cam: CameraModel
) -> tuple[float, float, float, float]:
    """Return (u, v, box_w, box_h) for a fruit at camera-frame position (forward, left, up)."""
    d, left, up = rel_cam
    f = cam.focal_px
    u = cam.width / 2 - f * left / d
    v = cam.height / 2 - f * up / d
    return u, v, f * fruit_w / d, f * fruit_h / d


def run_episode(
    controller,
    noise: SensorNoise,
    rng: np.random.Generator,
    cfg: EpisodeConfig | None = None,
    cam: CameraModel | None = None,
    dyn: Dynamics | None = None,
    keep_trace: bool = False,
) -> EpisodeResult:
    cfg, cam, dyn = cfg or EpisodeConfig(), cam or CameraModel(), dyn or Dynamics()
    controller.reset()

    # Initial pose: fruit at the origin, drone somewhere in front of it, roughly facing it.
    d0 = rng.uniform(*cfg.start_distance_m)
    bearing = math.radians(rng.uniform(-cfg.start_bearing_deg, cfg.start_bearing_deg))
    elev = math.radians(rng.uniform(-cfg.start_elevation_deg, cfg.start_elevation_deg))
    # Drone straight in front of the fruit, below/above it by `elev`, and turned away by `bearing`.
    pos = np.array([-d0, 0.0, -d0 * math.tan(elev)])
    yaw = -bearing
    vel_body = np.zeros(3)  # vx, vz, yaw_rate actually achieved
    wind = np.zeros(2)  # lateral (world y), vertical

    fruit_w = max(0.04, rng.normal(noise.fruit_width_mean_m, noise.fruit_width_std_m))
    fruit_h = fruit_w * cfg.fruit_height_ratio
    midas_err = rng.normal(0, noise.midas_rel_std)
    est: float | None = None
    unseen_s, t, path = 0.0, 0.0, 0.0
    trace = []

    def cam_frame() -> np.ndarray:
        rel = -pos  # fruit (origin) relative to drone, world frame
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1], rel[2]])

    while t < cfg.max_time_s:
        rel = cam_frame()
        d_true = float(rel[0])
        if d_true < cfg.collision_m:
            return EpisodeResult("collision", t, d_true, float(np.hypot(rel[1], rel[2])), path, trace=trace)

        # --- perception ---
        obs = None
        if d_true > 0:
            u, v, bw, bh = _project(rel, fruit_w, fruit_h, cam)
            in_view = 0 <= u < cam.width and 0 <= v < cam.height
            if in_view and rng.random() >= noise.miss_prob:
                u += rng.normal(0, noise.centre_jitter_frac) * bw
                v += rng.normal(0, noise.centre_jitter_frac) * bh
                bw_m = bw * math.exp(rng.normal(0, noise.log_size_std))
                bh_m = bh * math.exp(rng.normal(0, noise.log_size_std))
                box = Box(int(u - bw_m / 2), int(v - bh_m / 2), int(u + bw_m / 2), int(v + bh_m / 2))
                clipped = box.clip(cam.width, cam.height)
                if clipped.is_valid():
                    if noise.range_method == "perfect":
                        raw = d_true
                    elif noise.range_method == "size":
                        touching = clipped != box
                        raw = (
                            (cam.focal_px * noise.fruit_width_mean_m / bw_m)
                            if not touching
                            else (est if est is not None else d_true * math.exp(midas_err))
                        )
                    else:
                        raw = d_true * math.exp(midas_err)
                    est = raw if est is None else noise.ema_alpha * raw + (1 - noise.ema_alpha) * est
                    obs = Observation(box=clipped, distance_m=est, frame_size=(cam.width, cam.height))
        midas_err = noise.midas_corr * midas_err + math.sqrt(1 - noise.midas_corr**2) * rng.normal(
            0, noise.midas_rel_std
        )

        unseen_s = 0.0 if obs is not None else unseen_s + cfg.dt
        if unseen_s >= cfg.lost_after_s:
            return EpisodeResult("lost", t, d_true, float(np.hypot(rel[1], rel[2])), path, trace=trace)

        # --- control ---
        cmd: VelocityCommand = controller.step(obs, cfg.dt)
        if keep_trace:
            trace.append((t, d_true, float(rel[1]), float(rel[2])))
        if cmd.ready:
            offset = float(max(abs(rel[1]), abs(rel[2])))
            lo, hi = cfg.success_range_m
            ok = lo <= d_true <= hi and offset <= cfg.success_offset_m
            err = None if obs is None else obs.distance_m - d_true
            return EpisodeResult("success" if ok else "false_trigger", t, d_true, offset, path, err, trace)

        # --- dynamics ---
        target = np.array([cmd.vx, cmd.vz, cmd.yaw_rate])
        vel_body += (target - vel_body) * (1 - math.exp(-cfg.dt / dyn.tau_s))
        a = math.exp(-cfg.dt / dyn.wind_corr_s)
        wind = a * wind + math.sqrt(1 - a * a) * rng.normal(0, dyn.wind_std_mps, size=2)
        c, s = math.cos(yaw), math.sin(yaw)
        step = np.array([vel_body[0] * c, vel_body[0] * s + wind[0], vel_body[1] + wind[1]]) * cfg.dt
        pos += step
        path += float(np.linalg.norm(step))
        yaw += vel_body[2] * cfg.dt
        t += cfg.dt

    rel = cam_frame()
    return EpisodeResult("timeout", t, float(rel[0]), float(np.hypot(rel[1], rel[2])), path, trace=trace)
