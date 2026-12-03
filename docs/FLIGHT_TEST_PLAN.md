# Flight test plan

A staged plan for moving from simulation to real flights safely. Each stage has a pass criterion. Don't move on until it passes.

**Hardware assumed:** Pluto (PlutoX) nano-drone over Wi-Fi, laptop running the perception pipeline, webcam or the drone's camera stream, a real or replica mango hanging from a string or branch.

## Safety rules (every stage)

- Propeller guards on. Indoor or netted area, at least 3 × 3 m clear, no people within 2 m.
- One person on the laptop, one with the **kill switch** (disarm key) and nothing else to do.
- Battery above 50 % at take-off; land at 30 %.
- Software limits: max forward speed 0.3 m/s, max climb 0.3 m/s, max yaw 20°/s (already the `Limits` defaults in `control.py`).
- Any unexpected motion means **land, don't debug in the air**.

## Stage 0: bench, no props

| Check | How | Pass |
|---|---|---|
| Perception on the flight camera | `run_pipeline.py --source <camera>` with the mango at 20–100 cm | fruit detected in > 90 % of frames, correct ripe/not-ripe |
| Distance calibration | `capture_distance_photos.py` + `eval_distance.py` with this camera | median relative error < 20 % for the method you will fly with |
| Command signs | `harvest_loop.py` without `--fly`; move the fruit left/right/up/down by hand | HUD shows YAW_LEFT/RIGHT, CLIMB/DESCEND in the correct directions |
| Latency | log time from frame capture to command | < 200 ms (the simulator assumed 10 Hz control) |

## Stage 1: hover only

`flight_test.py`: arm, take off, hover 5 s, land. **Pass:** 5 consecutive clean flights, drift < 30 cm.

## Stage 2: one axis at a time

Enable a single control axis while the others are held neutral:

1. **yaw only:** fruit placed 1 m away, 20° to the side. Pass: centres within 3 s, no oscillation.
2. **height only:** fruit 20 cm above or below the axis. Pass: centres within 3 s.
3. **forward only:** fruit centred at 1.5 m. Pass: stops between 15 and 30 cm, never closer than 10 cm.

Record each with `--save` and keep the videos. They're the evidence.

## Stage 3: full approach

All axes on, 10 approaches from random start positions 0.8–2 m away. Record the same outcomes as the simulator (success, false trigger, collision, lost, timeout) so the numbers are directly comparable with `results/control_experiments.json`.

**Pass:** ≥ 8 / 10 successes and zero collisions.

## Known gaps before Stage 3

- The Pluto integration (`hardware/pluto/`) only maps the discrete rule-based commands to RC inputs. Using the PID controller needs a mapping from velocity to RC values (stick offset per m/s and per °/s). Measure it in Stage 2, one axis at a time.
- There's no cutting tool on the Pluto, so "harvest" means a confirmed hold at cut distance.
