"""
pixhawk_interface.py
=============================================================
Live MAVLink communication with the Pixhawk, for running the GPS-denied
pipeline on real hardware (Raspberry Pi + Pixhawk via ArduPilot).

Two directions of data flow:
  1. READ from Pixhawk: barometric altitude, heading (yaw) - live, every
     time you need a new VO/satellite correction step
  2. SEND to Pixhawk: our estimated position, as a GPS_INPUT MAVLink
     message - this is what ArduPilot fuses in as an external position fix

REQUIRED ArduPilot parameters (set via Mission Planner/QGroundControl
before this will actually be used for navigation) - see project notes
from earlier in this conversation for the EK3_SRC1_* parameter details.
"""

import time
import math
from pymavlink import mavutil


class PixhawkInterface:
    def __init__(self, connection_string="/dev/serial0", baud=921600):
        """
        connection_string examples:
          "/dev/serial0"        - Pi GPIO UART
          "/dev/ttyUSB0"         - USB-to-serial adapter
          "udp:127.0.0.1:14550"  - SITL/simulation testing
        """
        print(f"Connecting to Pixhawk on {connection_string} @ {baud}...")
        self.master = mavutil.mavlink_connection(connection_string, baud=baud)
        heartbeat = self.master.wait_heartbeat(timeout=10)
        if heartbeat is None:
            raise TimeoutError(
                "No heartbeat received within 10 seconds - connection may be to the "
                "wrong port, or nothing is actually listening/sending on it."
            )
        print(f"Connected: system {self.master.target_system}, "
              f"component {self.master.target_component}")

        self._latest_altitude_m = None
        self._latest_heading_deg = None

    def request_data_streams(self, rate_hz=10):
        """Ask the Pixhawk to stream the messages we need at a set rate."""
        self.master.mav.request_data_stream_send(
            self.master.target_system, self.master.target_component,
            mavutil.mavlink.MAV_DATA_STREAM_ALL, rate_hz, 1
        )

    def update(self, timeout=0.1):
        """
        Call this frequently (e.g. every loop iteration) to process incoming
        messages and update the latest altitude/heading.
        """
        msg = self.master.recv_match(
            type=["VFR_HUD", "GLOBAL_POSITION_INT", "ATTITUDE"],
            blocking=True, timeout=timeout
        )
        if msg is None:
            return

        if msg.get_type() == "VFR_HUD":
            self._latest_altitude_m = msg.alt
            self._latest_heading_deg = msg.heading
        elif msg.get_type() == "GLOBAL_POSITION_INT":
            self._latest_altitude_m = msg.relative_alt / 1000.0
        elif msg.get_type() == "ATTITUDE":
            self._latest_heading_deg = math.degrees(msg.yaw) % 360

    def get_altitude_m(self):
        return self._latest_altitude_m

    def get_heading_deg(self):
        return self._latest_heading_deg

    def wait_for_valid_telemetry(self, timeout_s=10.0):
        start = time.time()
        while time.time() - start < timeout_s:
            self.update(timeout=0.5)
            if self._latest_altitude_m is not None and self._latest_heading_deg is not None:
                print(f"Got telemetry: altitude={self._latest_altitude_m:.1f}m, "
                      f"heading={self._latest_heading_deg:.1f} deg")
                return True
        return False

    def send_global_vision_position_estimate(self, lat, lon, altitude_m):
        """
        Sends our computed GPS-denied position estimate to the Pixhawk using
        GPS_INPUT - tells ArduPilot "here is a GPS-like position fix". This
        is the simplest way to feed in an external position estimate for a
        system that fundamentally produces lat/lon, like ours.

        NOTE: Requires ArduPilot GPS_TYPE (or secondary GPS slot) configured
        to accept external GPS input.
        """
        timestamp_us = int(time.time() * 1e6)

        self.master.mav.gps_input_send(
            timestamp_us,
            0,
            mavutil.mavlink.GPS_INPUT_IGNORE_FLAG_VEL_HORIZ |
            mavutil.mavlink.GPS_INPUT_IGNORE_FLAG_VEL_VERT |
            mavutil.mavlink.GPS_INPUT_IGNORE_FLAG_SPEED_ACCURACY,
            0, 0,
            3,                        # fix_type (3 = 3D fix)
            int(lat * 1e7),
            int(lon * 1e7),
            altitude_m,
            1.0, 1.0,
            0.0, 0.0, 0.0,
            1.0, 1.0, 1.0,
            10,
        )

    def close(self):
        self.master.close()


if __name__ == "__main__":
    # Quick connectivity test - run this FIRST, on the bench, before wiring
    # in the full pipeline, to confirm MAVLink communication works at all.
    print("Testing Pixhawk connection...")
    pixhawk = PixhawkInterface(connection_string="/dev/ttyACM0", baud=115200)
    pixhawk.request_data_streams()

    if pixhawk.wait_for_valid_telemetry():
        print("SUCCESS - receiving live telemetry from Pixhawk")
    else:
        print("FAILED - no telemetry received, check wiring/baud rate/connection string")

    # --- Send test: verify GPS_INPUT is accepted after setting GPS1_TYPE=MAVLink ---
    print("\nSending test GPS_INPUT messages for 10 seconds...")
    print("Watch Mission Planner's map - the aircraft icon should MOVE to this new spot.")
    # Shifted ~110m north and ~100m east from the first test coordinate -
    # a clearly different, visible location on the map
    test_lat, test_lon = 24.793700, 93.967250
    altitude = pixhawk.get_altitude_m() or 100.0

    for i in range(20):
        pixhawk.send_global_vision_position_estimate(test_lat, test_lon, altitude)
        print(f"  Sent fix #{i+1}: {test_lat:.6f}, {test_lon:.6f}, alt={altitude:.1f}m")
        time.sleep(0.5)

    print("\nDone sending. Check Mission Planner: does GPS status show a fix now?")
    print("(GPS1 or GPS2 depending on which slot you set to MAVLink)")

    pixhawk.close()
