"""Closed-loop approach episodes in a rendered 3D mango-tree scene, with the REAL perception pipeline.

Every frame is rendered with MuJoCo and passed through the actual YOLOv8 -> ResNet34 -> MiDaS ->
tracker -> target-lock pipeline; a controller (rule-based or PID) moves the drone. MuJoCo also
renders exact depth and per-pixel object identity, which gives ground truth for:

  * distance error of MiDaS and fruit-size ranging (per frame, vs. exact depth),
  * ripe-target precision (fruit textures come from the held-out ripeness test split, so each
    fruit's ripe / not-ripe label is known and was never seen by the classifier),
  * approach outcome (success, wrong fruit, false trigger, collision, lost, timeout).

    python simulation/run_mujoco_episodes.py --episodes 40          # ~30 min on an RTX 3060 laptop
    python simulation/run_mujoco_episodes.py --episodes 3 --quick   # smoke test
Writes results/mujoco_episodes.json and docs/figures/mujoco_approach.gif.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from mujoco_orchard import HFOV_DEG, SceneRenderer, build_scene  # noqa: E402

from mango_harvest.control import BangBangController, Observation, PIDController  # noqa: E402
from mango_harvest.pipeline import HarvestPipeline, PipelineConfig  # noqa: E402
from mango_harvest.sim import Dynamics  # noqa: E402
from mango_harvest.viz import draw_hud  # noqa: E402

DT = 0.1
OUTCOMES = ["success", "wrong_fruit", "false_trigger", "collision", "lost", "timeout"]


def box_fruit(seg_ids: np.ndarray, box, renderer: SceneRenderer, fruit_by_name: dict) -> str | None:
    """Ground-truth identity of a detection: the fruit covering most of its box (>= 25 %), else None."""
    roi = seg_ids[box.y1 : box.y2, box.x1 : box.x2]
    if roi.size == 0:
        return None
    ids, counts = np.unique(roi, return_counts=True)
    for i in np.argsort(-counts):
        name = renderer.geom_name(int(ids[i]))
        if name in fruit_by_name:
            return name if counts[i] >= 0.25 * roi.size else None
    return None


def run_episode(pipe, ctl, rng, asset_dir: Path, max_time: float, record: list | None = None) -> dict:
    model, fruit = build_scene(rng, asset_dir)
    fruit_by_name = {f.geom_name: f for f in fruit}
    renderer = SceneRenderer(model)
    pipe.reset()
    ctl.reset()
    dyn = Dynamics()

    # Start 0.9-2.0 m in front of a random fruit, offset and turned so it is off-centre.
    anchor = fruit[int(rng.integers(len(fruit)))]
    d0 = rng.uniform(0.9, 2.0)
    pos = anchor.pos + np.array([-d0, rng.uniform(-0.3, 0.3), rng.uniform(-0.25, 0.25)])
    yaw = math.atan2(anchor.pos[1] - pos[1], anchor.pos[0] - pos[0]) + math.radians(rng.uniform(-12, 12))
    vel = np.zeros(3)
    wind = np.zeros(2)
    frames, t, unseen = [], 0.0, 0.0
    outcome, target_name = "timeout", None

    while t < max_time:
        renderer.set_pose(pos, yaw)
        bgr, depth, seg = renderer.render()
        seg_ids = seg  # geom ids
        res = pipe.process(bgr)

        obs = None
        if res.target is not None:
            tgt = res.target
            target_name = box_fruit(seg_ids, tgt.box, renderer, fruit_by_name)
            gt_cm = None
            if target_name is not None:
                roi_d = depth[tgt.box.y1 : tgt.box.y2, tgt.box.x1 : tgt.box.x2]
                roi_s = seg_ids[tgt.box.y1 : tgt.box.y2, tgt.box.x1 : tgt.box.x2]
                gid = [
                    k for k, v in enumerate([renderer.geom_name(i) for i in range(model.ngeom)]) if v == target_name
                ][0]
                gt_cm = float(np.median(roi_d[roi_s == gid]) * 100)
            frames.append(
                {
                    "t": round(t, 2),
                    "gt_cm": gt_cm,
                    "midas_cm": tgt.distance_midas_cm,
                    "size_cm": tgt.distance_size_cm,
                    "target_is_fruit": target_name is not None,
                    "target_truly_ripe": fruit_by_name[target_name].ripe if target_name else None,
                }
            )
            obs = Observation(tgt.box, tgt.distance_cm / 100, pipe.cfg.frame_size)

        if record is not None:
            record.append(draw_hud(bgr, res))

        # Collision: camera within 5 cm of any fruit surface, measured on the true geometry.
        for f in fruit:
            if np.linalg.norm(f.pos - pos) < f.width_m / 2 + 0.05:
                outcome = "collision"
                break
        if outcome == "collision":
            break

        unseen = 0.0 if obs is not None else unseen + DT
        if unseen >= 2.0:
            outcome = "lost"
            break

        cmd = ctl.step(obs, DT)
        if cmd.ready:
            f = fruit_by_name.get(target_name) if target_name else None
            if f is None or not f.ripe:
                outcome = "wrong_fruit"
            else:
                c, s = math.cos(yaw), math.sin(yaw)
                rel = f.pos - pos
                fwd = c * rel[0] + s * rel[1] - f.width_m / 2  # distance to the fruit's front surface
                lat, vert = -s * rel[0] + c * rel[1], rel[2]
                ok = 0.10 <= fwd <= 0.30 and max(abs(lat), abs(vert)) <= 0.04
                outcome = "success" if ok else "false_trigger"
            break

        # Same first-order response and gusts as the kinematic simulator.
        vel += (np.array([cmd.vx, cmd.vz, cmd.yaw_rate]) - vel) * (1 - math.exp(-DT / dyn.tau_s))
        a = math.exp(-DT / dyn.wind_corr_s)
        wind = a * wind + math.sqrt(1 - a * a) * rng.normal(0, dyn.wind_std_mps, size=2)
        c, s = math.cos(yaw), math.sin(yaw)
        pos = pos + np.array([vel[0] * c, vel[0] * s + wind[0], vel[1] + wind[1]]) * DT
        yaw += vel[2] * DT
        t += DT

    return {
        "outcome": outcome,
        "time_s": round(t, 1),
        "frames": frames,
        "n_fruit": len(fruit),
        "n_ripe_fruit": sum(f.ripe for f in fruit),
    }


def summarise(eps: list[dict]) -> dict:
    n = len(eps)
    c = Counter(e["outcome"] for e in eps)
    triggered = [e for e in eps if e["outcome"] in ("success", "wrong_fruit", "false_trigger")]
    frames = [f for e in eps for f in e["frames"] if f["gt_cm"]]

    def err(key):
        pairs = np.array([(f["gt_cm"], f[key]) for f in frames if f[key] is not None], dtype=float)
        if not len(pairs):
            return None
        e = pairs[:, 1] - pairs[:, 0]
        rel = e / pairs[:, 0]
        return {
            "n_frames": int(len(pairs)),
            "mae_cm": float(np.abs(e).mean()),
            "median_abs_rel_error": float(np.median(np.abs(rel))),
            "bias_cm": float(e.mean()),
            "within_20pct": float(np.mean(np.abs(rel) <= 0.2)),
        }

    labelled = [f for e in eps for f in e["frames"] if f["target_truly_ripe"] is not None]
    return {
        "episodes": n,
        "success_rate": c["success"] / n,
        "outcomes": {o: c[o] / n for o in OUTCOMES},
        "ripe_target_precision_at_trigger": (
            sum(e["outcome"] != "wrong_fruit" for e in triggered) / len(triggered) if triggered else None
        ),
        "frames_target_is_ripe_fruit": (sum(f["target_truly_ripe"] for f in labelled) / len(labelled))
        if labelled
        else None,
        "median_time_to_success_s": float(np.median([e["time_s"] for e in eps if e["outcome"] == "success"]))
        if c["success"]
        else None,
        "distance_error": {"midas": err("midas_cm"), "size": err("size_cm")},
    }


def save_gif(frames: list[np.ndarray], path: Path, width: int = 480) -> None:
    imgs = []
    for f in frames[::2]:
        h = int(f.shape[0] * width / f.shape[1])
        rgb = cv2.cvtColor(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        imgs.append(
            Image.fromarray(rgb).quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        )
    imgs += [imgs[-1]] * 6
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=150, loop=0, optimize=True)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40, help="per configuration")
    ap.add_argument("--max-time", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--asset-dir", default="data/sim_assets")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results, t0 = {}, time.time()
    gif_frames: list[np.ndarray] = []
    for ranging in ("midas", "size"):
        cfg = PipelineConfig(device=device, stem_weights=None, range_method=ranging, hfov_deg=HFOV_DEG)
        pipe = HarvestPipeline(cfg)
        focal = (cfg.frame_size[0] / 2) / math.tan(math.radians(HFOV_DEG) / 2)
        for name, ctl in (("rule-based", BangBangController()), ("PID", PIDController(focal_px=focal))):
            rng = np.random.default_rng(args.seed)  # same scenes for every configuration
            eps = []
            for i in range(args.episodes):
                record = gif_frames if (ranging == "size" and name == "PID" and not gif_frames) else None
                ep = run_episode(pipe, ctl, rng, Path(args.asset_dir), args.max_time, record)
                eps.append(ep)
                if record is not None and ep["outcome"] != "success":
                    gif_frames.clear()  # keep looking for a successful run to show
                print(
                    f"{ranging:5s} {name:10s} ep {i:2d}: {ep['outcome']:13s} {ep['time_s']:5.1f}s  [{time.time() - t0:.0f}s]"
                )
            key = f"{name} | {ranging}"
            results[key] = {
                "summary": summarise(eps),
                "episodes": [{k: v for k, v in e.items() if k != "frames"} for e in eps],
            }
            s = results[key]["summary"]
            print(f"== {key}: success {s['success_rate']:.2f} {s['outcomes']}")

    out = Path("results/mujoco_episodes_quick.json" if args.quick else "results/mujoco_episodes.json")
    out.write_text(json.dumps({"settings": vars(args), "results": results}, indent=2))
    print("wrote", out, f"in {time.time() - t0:.0f}s")
    if gif_frames and not args.quick:
        save_gif(gif_frames, Path("docs/figures/mujoco_approach.gif"))


if __name__ == "__main__":
    main()
