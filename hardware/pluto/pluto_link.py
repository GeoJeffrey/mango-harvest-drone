"""Connection helpers for the Pluto (PlutoX) nano-drone over Wi-Fi/MSP.

Status: experimental. Takeoff/hover/land and the visual-servo command mapping
are implemented; vision-guided flight has not been validated.
"""

from __future__ import annotations

from plutocontrol import Pluto

from mango_harvest.guidance import Command, Guidance

NEUTRAL = 1500


def patch_pluto() -> None:
    """Stop a dropped socket from crashing plutocontrol's background sender thread."""

    def safe_send_request_msp(self, data):
        if self.connected and getattr(self, "client", None):
            try:
                self.client.send(bytes.fromhex(data))
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError) as exc:
                self.connected = False
                print(f"[WARN] drone connection dropped: {exc}")
        elif not getattr(self, "_error_logged", False):
            print("[WARN] not connected to drone")
            self._error_logged = True

    Pluto.send_request_msp = safe_send_request_msp


def apply_guidance(drone: Pluto, g: Guidance) -> None:
    """Map one Guidance step onto Pluto RC commands (bang-bang visual servoing)."""
    cmds = set(g.commands)
    if Command.YAW_RIGHT in cmds:
        drone.right_yaw()
    elif Command.YAW_LEFT in cmds:
        drone.left_yaw()
    else:
        with drone._lock:
            drone.rcYaw = NEUTRAL

    if Command.DESCEND in cmds:
        drone.decrease_height()
    elif Command.CLIMB in cmds:
        drone.increase_height()
    else:
        with drone._lock:
            drone.rcThrottle = NEUTRAL

    if Command.APPROACH in cmds:
        drone.forward()
    else:
        with drone._lock:
            drone.rcPitch = NEUTRAL
