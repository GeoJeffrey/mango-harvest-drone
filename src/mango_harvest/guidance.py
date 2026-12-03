"""Turn the selected target into image-space alignment errors and a discrete command.

The drone is steered with a simple bang-bang visual-servoing rule: yaw and climb
until the target is inside a dead-zone around the image centre, then move forward
until the estimated distance is below the cut threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .geometry import Box


class Command(str, Enum):
    YAW_LEFT = "YAW_LEFT"
    YAW_RIGHT = "YAW_RIGHT"
    CLIMB = "CLIMB"
    DESCEND = "DESCEND"
    APPROACH = "APPROACH"
    IN_RANGE = "IN_RANGE"
    HOLD = "HOLD"


@dataclass(frozen=True)
class Guidance:
    dx: int
    dy: int
    distance_cm: float
    commands: tuple[Command, ...]
    in_range: bool
    centred: bool

    @property
    def ready_to_cut(self) -> bool:
        return self.in_range and self.centred

    def describe(self) -> str:
        parts = []
        for c in self.commands:
            parts.append(f"{c.value} ({self.distance_cm:.0f}cm)" if c is Command.APPROACH else c.value)
        return " | ".join(parts)


def compute_guidance(
    target: Box,
    distance_cm: float,
    frame_size: tuple[int, int],
    cut_distance_cm: float = 25.0,
    deadzone_px: int = 35,
) -> Guidance:
    """Compute alignment errors and the command list for one target.

    dx > 0 means the target is right of centre; dy > 0 means it is below centre.
    """
    width, height = frame_size
    cx, cy = target.center
    dx, dy = cx - width // 2, cy - height // 2

    commands: list[Command] = []
    if abs(dx) > deadzone_px:
        commands.append(Command.YAW_RIGHT if dx > 0 else Command.YAW_LEFT)
    if abs(dy) > deadzone_px:
        commands.append(Command.DESCEND if dy > 0 else Command.CLIMB)
    centred = not commands

    in_range = distance_cm <= cut_distance_cm
    commands.append(Command.IN_RANGE if in_range else Command.APPROACH)
    if centred and in_range:
        commands = [Command.HOLD, Command.IN_RANGE]

    return Guidance(dx, dy, distance_cm, tuple(commands), in_range, centred)
