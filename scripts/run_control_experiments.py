"""Closed-loop controller experiments in the lightweight simulator (src/mango_harvest/sim.py).

1. Tune PID gains by grid search on TUNING seeds (MiDaS ranging, measured detector noise).
2. Evaluate rule-based vs. tuned PID on separate EVALUATION seeds, for each ranging method.
3. Sweep the (unmeasured) MiDaS error level to show how robust each combination is.

    python scripts/run_control_experiments.py              # full run, ~10 min
    python scripts/run_control_experiments.py --quick      # smoke test
Writes results/control_experiments.json and docs/figures/control_results.png.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mango_harvest.control import PID, BangBangController, PIDController
from mango_harvest.sim import CameraModel, Dynamics, EpisodeConfig, SensorNoise, run_episode

CAM = CameraModel()
OUTCOMES = ["success", "false_trigger", "collision", "lost", "timeout"]
TUNE_SEED, EVAL_SEED = 1000, 2000


def measured_noise() -> SensorNoise:
    path = Path("results/detector_noise.json")
    if not path.exists():
        return SensorNoise()
    m = json.loads(path.read_text())
    return SensorNoise(
        centre_jitter_frac=m["centre_error_std_frac_of_box"],
        log_size_std=(m["log_width_error_std"] + m["log_height_error_std"]) / 2,
        miss_prob=m["per_fruit_miss_rate"],
    )


def make_pid(g: dict) -> PIDController:
    return PIDController(
        focal_px=CAM.focal_px,
        yaw_pid=PID(kp=g["kp_yaw"], ki=0.1, kd=0.05, i_limit=0.3),
        z_pid=PID(kp=g["kp_z"], ki=g["ki_z"], kd=0.05, i_limit=0.3),
        x_pid=PID(kp=g["kp_x"], kd=0.05),
    )


def evaluate(make_ctl, noise: SensorNoise, n: int, seed: int) -> dict:
    ctl, rng = make_ctl(), np.random.default_rng(seed)
    res = [run_episode(ctl, noise, rng, EpisodeConfig(), CAM, Dynamics()) for _ in range(n)]
    c = Counter(r.outcome for r in res)
    succ = [r for r in res if r.outcome == "success"]
    k = c["success"]
    p = k / n
    return {
        "n": n,
        "success_rate": p,
        "success_ci95": [max(0.0, p - 1.96 * (p * (1 - p) / n) ** 0.5), min(1.0, p + 1.96 * (p * (1 - p) / n) ** 0.5)],
        "outcomes": {o: c[o] / n for o in OUTCOMES},
        "median_time_to_success_s": float(np.median([r.time_s for r in succ])) if succ else None,
        "median_final_offset_cm": float(np.median([r.final_offset_m for r in succ]) * 100) if succ else None,
        "median_path_m": float(np.median([r.path_length_m for r in succ])) if succ else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from results/control_experiments.json")
    args = ap.parse_args()
    if args.plot_only:
        plot(json.loads(Path("results/control_experiments.json").read_text()), Path("docs/figures/control_results.png"))
        return
    n_tune, n_eval, n_sweep = (30, 60, 40) if args.quick else (150, 500, 300)
    t0 = time.time()
    base = measured_noise()

    # ---- 1. tune PID on tuning seeds ----
    grid = {
        "kp_yaw": [1.0, 1.6, 2.5, 4.0],
        "kp_z": [1.0, 2.5, 4.0, 6.0],
        "ki_z": [0.2, 1.0, 2.0],
        "kp_x": [0.5, 0.8, 1.2, 1.8],
    }
    tuning = []
    for values in itertools.product(*grid.values()):
        g = dict(zip(grid, values, strict=True))
        r = evaluate(lambda g=g: make_pid(g), base, n_tune, TUNE_SEED)
        tuning.append({"gains": g, "success_rate": r["success_rate"], "median_time": r["median_time_to_success_s"]})
    best = max(tuning, key=lambda x: (x["success_rate"], -(x["median_time"] or 1e9)))
    gains = best["gains"]
    print(f"tuned PID gains {gains} (tuning success {best['success_rate']:.2f})  [{time.time() - t0:.0f}s]")

    controllers = {"rule-based": BangBangController, "PID": lambda: make_pid(gains)}

    # ---- 2. evaluation on fresh seeds ----
    evaluation = {}
    for ranging in ["perfect", "midas", "size"]:
        noise = replace(base, range_method=ranging)
        for name, mk in controllers.items():
            key = f"{name} | {ranging}"
            evaluation[key] = evaluate(mk, noise, n_eval, EVAL_SEED)
            e = evaluation[key]
            print(f"{key:22s} success {e['success_rate']:.3f}  {e['outcomes']}  t={e['median_time_to_success_s']}")

    # ---- 3. robustness to MiDaS error level ----
    sweep_levels = [0.0, 0.1, 0.2, 0.3, 0.4]
    sweep = {}
    for name, mk in controllers.items():
        sweep[name] = [
            evaluate(mk, replace(base, range_method="midas", midas_rel_std=s), n_sweep, EVAL_SEED + 1)["success_rate"]
            for s in sweep_levels
        ]
    print(f"done in {time.time() - t0:.0f}s")

    out = {
        "settings": {
            "camera": asdict(CAM),
            "noise_base": asdict(base),
            "dynamics": asdict(Dynamics()),
            "episode": asdict(EpisodeConfig()),
            "n_tune": n_tune,
            "n_eval": n_eval,
            "n_sweep": n_sweep,
            "seeds": {"tune": TUNE_SEED, "eval": EVAL_SEED, "sweep": EVAL_SEED + 1},
        },
        "pid_tuning": {"grid": grid, "best_gains": gains, "all": tuning},
        "evaluation": evaluation,
        "midas_error_sweep": {"levels_log_std": sweep_levels, "success_rate": sweep},
    }
    name = "control_experiments_quick.json" if args.quick else "control_experiments.json"
    Path("results", name).write_text(json.dumps(out, indent=2))
    plot(out, Path("docs/figures/control_results.png") if not args.quick else None)


def plot(out: dict, path: Path | None) -> None:
    if path is None:
        return
    ink, ink2, grid_c = "#191919", "#666666", "#e6e6e6"
    colors = {"rule-based": "#f47230", "PID": "#257de0"}
    plt.rcParams.update(
        {"font.size": 10, "text.color": ink, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2}
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.2, 1]})

    ev = out["evaluation"]
    rangings = ["perfect", "midas", "size"]
    labels = {"perfect": "perfect\ndistance", "midas": "MiDaS\n(calibrated)", "size": "fruit-size\nranging"}
    x = np.arange(len(rangings))
    for i, ctl in enumerate(["rule-based", "PID"]):
        vals = [ev[f"{ctl} | {r}"]["success_rate"] * 100 for r in rangings]
        lo = [ev[f"{ctl} | {r}"]["success_ci95"][0] * 100 for r in rangings]
        hi = [ev[f"{ctl} | {r}"]["success_ci95"][1] * 100 for r in rangings]
        xs = x + (i - 0.5) * 0.34
        a1.bar(xs, vals, width=0.32, color=colors[ctl], label=ctl)
        a1.errorbar(
            xs,
            vals,
            yerr=[np.subtract(vals, lo), np.subtract(hi, vals)],
            fmt="none",
            ecolor=ink2,
            elinewidth=1,
            capsize=3,
        )
        for xx, v in zip(xs, vals, strict=True):
            a1.text(xx, 2, f"{v:.0f}", ha="center", va="bottom", color="white", fontsize=9, fontweight="bold")
    a1.set_xticks(x, [labels[r] for r in rangings])
    a1.set_ylim(0, 100)
    a1.set_ylabel("Successful approaches (%)")
    a1.set_title(f"Approach success, {out['settings']['n_eval']} simulated runs each (95% CI)", loc="left", fontsize=11)
    a1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)

    sw = out["midas_error_sweep"]
    lv = [v * 100 for v in sw["levels_log_std"]]
    for ctl in ["rule-based", "PID"]:
        a2.plot(
            lv,
            [v * 100 for v in sw["success_rate"][ctl]],
            color=colors[ctl],
            lw=2,
            marker="o",
            ms=5,
            label=f"{ctl}, MiDaS",
        )
        a2.plot(
            lv,
            [ev[f"{ctl} | size"]["success_rate"] * 100] * len(lv),  # size ranging ignores MiDaS error
            color=colors[ctl],
            lw=1.5,
            ls="--",
            label=f"{ctl}, fruit-size (reference)",
        )
    a2.set_xlabel("MiDaS distance error (std, % of distance)")
    a2.set_ylabel("Successful approaches (%)")
    a2.set_ylim(0, 100)
    a2.set_title("Sensitivity to depth error", loc="left", fontsize=11)
    a2.legend(frameon=False, fontsize=8.5, loc="lower left")
    for ax in (a1, a2):
        ax.grid(axis="y", color=grid_c, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(grid_c)
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    print("wrote", path)


if __name__ == "__main__":
    main()
