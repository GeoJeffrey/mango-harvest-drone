# Simulation: AirSim + Unreal Engine 4.27

Status: **in progress.** The orchard environment is built and the drone flies in it. Closed-loop runs of the perception pipeline are not complete yet.

## Environment

- Unreal Engine **4.27** project `MangoOrchard` with the **AirSim** plugin enabled
- Custom map `Mango_Orchad_Map`: mango-tree meshes placed in rows on textured ground
- AirSim `SimpleFlight` multirotor with a forward RGB camera (640x480)

The Unreal project is about 2 GB of binary assets, so it isn't stored in this repository. To rebuild it:

1. Install UE 4.27 and build AirSim from source ([AirSim docs](https://microsoft.github.io/AirSim/build_windows/)).
2. Create a blank C++ project, copy `Unreal/Plugins/AirSim` into it and enable it in the `.uproject`.
3. Import a mango-tree model, scatter it with the foliage tool, and set the GameMode override to `AirSimGameMode`.
4. Copy [`settings.json`](settings.json) to `Documents/AirSim/settings.json`.

## Running the pipeline against the simulator

[`airsim_source.py`](airsim_source.py) reads frames from the AirSim camera and runs the same `HarvestPipeline` used on real images. It turns each `Guidance` step into a body-frame velocity command.

```bash
pip install -e ".[ml,airsim]"
python simulation/airsim_source.py            # perception only, drone hovers
python simulation/airsim_source.py --fly      # closed-loop approach
```

## Closed-loop experiments with ground truth

[`run_episodes.py`](run_episodes.py) is the full experiment harness. It teleports the drone to random poses in front of the trees listed in a JSON file (see [`trees.example.json`](trees.example.json)) and flies the approach with the rule-based or PID controller. On every frame it logs the MiDaS and fruit-size distance estimates against **ground truth** read from AirSim's `DepthPlanar` image inside the target box.

```bash
python simulation/run_episodes.py --trees simulation/trees.json --episodes 50 --controller pid
python simulation/run_episodes.py --trees simulation/trees.json --episodes 50 --controller rule
```

> **Not yet run.** Unreal Engine 4.27 has to be reinstalled on the development machine first. Until then, the controller comparison comes from the lightweight simulator in [`src/mango_harvest/sim.py`](../src/mango_harvest/sim.py), which models camera geometry, drone response and measured detector noise, but not rendering or physics.

## What to measure

| Metric | Definition |
|---|---|
| Ripe-target precision | fraction of approached fruit that are ripe (ground truth from the scene's mesh labels) |
| Approach success | fraction of runs that end centred within the cut distance without collision |
| Distance error | MiDaS-calibrated distance vs. AirSim ground-truth depth (`DepthPlanar`) |

The last metric matters most. AirSim provides exact depth, which allows the first quantitative check of the monocular distance estimate.
