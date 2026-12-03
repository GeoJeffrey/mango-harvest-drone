"""Choose which fruit to fly to, and stick with it.

Re-picking "the nearest ripe fruit" every frame makes the target flicker between
fruit at similar distances, because monocular depth is noisy, and the drone
would zig-zag. Instead we lock onto a track and only re-select when that track
disappears or is no longer classified ripe.
"""

from __future__ import annotations

from typing import Protocol, TypeVar


class Candidate(Protocol):
    track_id: int
    is_ripe: bool | None
    distance_cm: float


T = TypeVar("T", bound=Candidate)


def select_target(fruits: list[T], locked_track: int | None) -> T | None:
    """Return the locked fruit if it is still visible and ripe, else the nearest ripe fruit."""
    ripe = [f for f in fruits if f.is_ripe]
    if not ripe:
        return None
    if locked_track is not None:
        for f in ripe:
            if f.track_id == locked_track:
                return f
    return min(ripe, key=lambda f: f.distance_cm)
