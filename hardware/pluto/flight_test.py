"""Bench flight test: connect, arm, take off, hover 5 s, land.

Run with propeller guards on, in an open space, with a hand on the kill switch.

    python hardware/pluto/flight_test.py 192.168.4.1
"""

import sys
import time

from plutocontrol import Pluto

from pluto_link import patch_pluto

ip = sys.argv[1] if len(sys.argv) > 1 else "192.168.4.1"
patch_pluto()
drone = Pluto(ip=ip, port=23)
drone.connect()
time.sleep(1)

if not drone.connected:
    sys.exit(f"could not connect to {ip}:23. Is this machine on the drone's Wi-Fi?")

try:
    drone.arm()
    time.sleep(2)
    drone.take_off()
    print("hovering 5 s")
    time.sleep(5)
    drone.land()
    time.sleep(3)
finally:
    drone.disarm()
    drone.disconnect()
