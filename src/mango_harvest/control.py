"""Flight controllers that turn a target observation into velocity commands.

Both controllers share one interface so the simulator, AirSim and hardware loops can swap them:

    cmd = controller.step(observation_or_None, dt)

Conventions (body frame of the drone, camera looking forward):
    vx        forward speed, m/s (positive = toward the fruit)
    vz        vertical speed, m/s (positive = up)
    yaw_rate  rad/s (positive = turn left, counter-clockwise seen from above)
Image offsets: dx > 0 means the target is right of centre, dy > 0 means below centre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .geometry import Box
from .guidance import Command, compute_guidance


@dataclass(frozen=True)
class Observation:
    """What the perception stack reports about the locked target in one frame."""

    box: Box
    distance_m: float
    frame_size: tuple[int, int]

    @property
    def offsets_px(self) -> tuple[int, int]:
        w, h = self.frame_size
        cx, cy = self.box.center
        return cx - w // 2, cy - h // 2


@dataclass(frozen=True)
class VelocityCommand:
    vx: float = 0.0
    vz: float = 0.0
    yaw_rate: float = 0.0
    ready: bool = False  # harvest condition confirmed


@dataclass(frozen=True)
class Limits:
    v_forward: float = 0.30  # m/s
    v_vertical: float = 0.30  # m/s
    yaw_rate: float = math.radians(20)  # rad/s


@dataclass
class _ReadyFilter:
    """Require the harvest condition for several consecutive frames before declaring ready."""

    frames: int = 3
    _count: int = 0

    def update(self, condition: bool) -> bool:
        self._count = self._count + 1 if condition else 0
        return self._count >= self.frames


@dataclass
class BangBangController:
    """The original rule-based steering: fixed-speed moves chosen by `compute_guidance`.

    Outside the dead-zone it yaws/climbs at full rate; it moves forward at full speed while the
    estimated distance exceeds the cut distance, even if the target is off-centre.
    """

    cut_distance_m: float = 0.25
    deadzone_px: int = 35
    limits: Limits = field(default_factory=Limits)
    confirm_frames: int = 3
    _ready: _ReadyFilter = field(init=False)

    def __post_init__(self) -> None:
        self._ready = _ReadyFilter(self.confirm_frames)

    def reset(self) -> None:
        self._ready = _ReadyFilter(self.confirm_frames)

    def step(self, obs: Observation | None, dt: float) -> VelocityCommand:
        if obs is None:
            self._ready.update(False)
            return VelocityCommand()  # hover and wait for the target to reappear
        g = compute_guidance(
            obs.box,
            obs.distance_m * 100,
            obs.frame_size,
            cut_distance_cm=self.cut_distance_m * 100,
            deadzone_px=self.deadzone_px,
        )
        cmds, lim = set(g.commands), self.limits
        yaw = -lim.yaw_rate if Command.YAW_RIGHT in cmds else (lim.yaw_rate if Command.YAW_LEFT in cmds else 0.0)
        vz = -lim.v_vertical if Command.DESCEND in cmds else (lim.v_vertical if Command.CLIMB in cmds else 0.0)
        vx = lim.v_forward if Command.APPROACH in cmds else 0.0
        ready = self._ready.update(g.ready_to_cut)
        return VelocityCommand(vx=vx, vz=vz, yaw_rate=yaw, ready=ready)


@dataclass
class PID:
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    i_limit: float = 1.0
    _i: float = 0.0
    _prev: float | None = None

    def reset(self) -> None:
        self._i, self._prev = 0.0, None

    def __call__(self, error: float, dt: float) -> float:
        self._i = max(-self.i_limit, min(self.i_limit, self._i + error * dt))
        d = 0.0 if self._prev is None or dt <= 0 else (error - self._prev) / dt
        self._prev = error
        return self.kp * error + self.ki * self._i + self.kd * d


def _clip(x: float, lim: float) -> float:
    return max(-lim, min(lim, x))


@dataclass
class PIDController:
    """Proportional-integral-derivative visual servoing with alignment-gated approach.

    - Yaw and height loops act on the target's *angular* offset from the optical axis
      (atan(dx / f)), so gains don't depend on distance.
    - Forward speed is proportional to the distance error and is scaled down while the
      target is off-centre: the drone first aligns, then closes in, instead of charging
      forward at full speed while still turning.
    """

    focal_px: float
    goal_distance_m: float = 0.20
    cut_distance_m: float = 0.25
    deadzone_px: int = 35
    limits: Limits = field(default_factory=Limits)
    align_full_speed_rad: float = math.radians(3)  # below this misalignment, approach at full rate
    align_stop_rad: float = math.radians(15)  # above this, don't approach at all
    confirm_frames: int = 3
    # Gains tuned in simulation (scripts/run_control_experiments.py, tuning seeds only).
    yaw_pid: PID = field(default_factory=lambda: PID(kp=4.0, ki=0.1, kd=0.05, i_limit=0.3))
    z_pid: PID = field(default_factory=lambda: PID(kp=6.0, ki=0.2, kd=0.05, i_limit=0.3))
    x_pid: PID = field(default_factory=lambda: PID(kp=0.8, kd=0.05))
    _ready: _ReadyFilter = field(init=False)

    def __post_init__(self) -> None:
        self._ready = _ReadyFilter(self.confirm_frames)

    def reset(self) -> None:
        for pid in (self.yaw_pid, self.z_pid, self.x_pid):
            pid.reset()
        self._ready = _ReadyFilter(self.confirm_frames)

    def step(self, obs: Observation | None, dt: float) -> VelocityCommand:
        if obs is None:
            self._ready.update(False)
            return VelocityCommand()
        dx, dy = obs.offsets_px
        ang_x = math.atan2(dx, self.focal_px)  # + = target to the right
        ang_y = math.atan2(dy, self.focal_px)  # + = target below
        lim = self.limits

        yaw_rate = _clip(-self.yaw_pid(ang_x, dt), lim.yaw_rate)  # turn right (negative) toward a right target
        # Height error in metres = angle * distance; climb toward a target above centre.
        vz = _clip(-self.z_pid(ang_y * obs.distance_m, dt), lim.v_vertical)

        misalign = max(abs(ang_x), abs(ang_y))
        span = self.align_stop_rad - self.align_full_speed_rad
        gate = 1.0 - min(1.0, max(0.0, (misalign - self.align_full_speed_rad) / span))
        vx = gate * _clip(self.x_pid(obs.distance_m - self.goal_distance_m, dt), lim.v_forward)
        vx = max(vx, -lim.v_forward * 0.5)  # allow gentle backing off if too close

        centred = abs(dx) <= self.deadzone_px and abs(dy) <= self.deadzone_px
        ready = self._ready.update(centred and obs.distance_m <= self.cut_distance_m)
        return VelocityCommand(vx=vx, vz=vz, yaw_rate=yaw_rate, ready=ready)
