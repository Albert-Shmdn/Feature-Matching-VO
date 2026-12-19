"""
record_calibration_switch.py  -  record calibration frames with a transmitter switch
=============================================================
Run this on the Pi BEFORE takeoff. It keeps the camera running and does nothing
until you flip a switch on your transmitter. While the switch is ON it saves
camera frames paired with the Pixhawk's GPS position, heading and altitude.
Flip it OFF to stop; flip it ON again to start a new segment.

Each ON period goes in its own folder (recording/seg_01/, seg_02/, ...) with
its own rec_metadata.csv, in the same format as frames_80_metadata.csv:
    filename, altitude_m, heading_deg, lat, lon   (+ extra info columns)
Run the calibration functions from inside ONE segment folder at a time, so
frames from different parts of the flight are never compared with each other.

FIRST, find which RC channel your switch is on (props OFF):
    python3 record_calibration_switch.py monitor
Flip the switch and see which channel number changes between about 1000 and 2000.
Then set RC_CHANNEL below.

Make sure that channel isn't set to do something in ArduPilot: check its
RCx_OPTION parameter is 0 (nothing) so flipping it doesn't also trigger a
flight function.

Connection: "/dev/serial0" @ 921600 on the drone, or through MAVProxy
(udpin:127.0.0.1:14551) on the bench. Stop with Ctrl+C.
"""

import csv
import os
import shutil
import sys
import time

import cv2
from pymavlink import mavutil

# =============================================================
# CONFIG
# =============================================================

PIXHAWK_CONNECTION = "/dev/ttyAMA0"     # Pi 5 GPIO UART (pins 8/10)
PIXHAWK_BAUD = 57600                    # must match SERIAL2_BAUD on the Pixhawk (57 = 57600, 921 = 921600)

RC_CHANNEL = 7              # the transmitter channel your switch is on (1-16)
RC_ON_ABOVE = 1700          # PWM above this = switch ON
RC_OFF_BELOW = 1300         # PWM below this = switch OFF (the gap prevents flicker)

CAMERA_SIZE = (1920, 1200)
RECORD_FPS = 1.0            # frames saved per second while the switch is ON
JPEG_QUALITY = 90

OUTPUT_DIR = "recording"

# The true height above ground for this flight, if you know it (e.g. 30.0).
# None = use the Pixhawk's height above its home point, which equals height
# above ground only if you took off from the same level you are flying over.
TRUE_AGL_OVERRIDE_M = None

MAX_TELEMETRY_AGE_S = 0.5   # skip frames when the position data is older than this
RC_STALE_S = 1.0            # RC data older than this counts as switch OFF (safe stop)
MIN_SATELLITES = 8          # frames with fewer satellites are marked (not dropped)
MIN_FREE_GB = 1.0           # stop recording if free disk space falls below this


class Telemetry:
    """Keeps the latest values from the Pixhawk."""

    def __init__(self, master):
        self.master = master
        self.lat = self.lon = self.rel_alt = self.heading = None
        self.fix_type = self.sats = None
        self.stamp = 0.0
        self.rc_pwm = None
        self.rc_stamp = 0.0
        self.all_rc = {}

    def poll(self):
        while True:
            msg = self.master.recv_match(
                type=["GLOBAL_POSITION_INT", "VFR_HUD", "GPS_RAW_INT", "RC_CHANNELS"],
                blocking=False)
            if msg is None:
                return
            t = msg.get_type()
            if t == "GLOBAL_POSITION_INT":
                self.lat, self.lon = msg.lat / 1e7, msg.lon / 1e7
                self.rel_alt = msg.relative_alt / 1000.0
                self.stamp = time.time()
            elif t == "VFR_HUD":
                self.heading = float(msg.heading)
            elif t == "GPS_RAW_INT":
                self.fix_type, self.sats = msg.fix_type, msg.satellites_visible
            elif t == "RC_CHANNELS":
                self.all_rc = {i: getattr(msg, f"chan{i}_raw", 0) for i in range(1, 17)}
                pwm = self.all_rc.get(RC_CHANNEL)
                # 0 and 65535 mean "no signal" in MAVLink
                self.rc_pwm = pwm if pwm not in (None, 0, 65535) else None
                self.rc_stamp = time.time()

    def ready(self):
        return None not in (self.lat, self.lon, self.rel_alt, self.heading)


def connect():
    print(f"Connecting to Pixhawk on {PIXHAWK_CONNECTION} ...")
    master = mavutil.mavlink_connection(PIXHAWK_CONNECTION, baud=PIXHAWK_BAUD)
    if master.wait_heartbeat(timeout=10) is None:
        raise RuntimeError("No heartbeat from the Pixhawk")
    master.mav.request_data_stream_send(
        master.target_system, master.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)
    return master


def monitor():
    """Print RC channel values so you can see which one your switch moves."""
    tel = Telemetry(connect())
    print("Flip the switch. Showing channels 1-16 (Ctrl+C to quit).\n")
    last = None
    try:
        while True:
            tel.poll()
            if tel.all_rc and tel.all_rc != last:
                print("  ".join(f"ch{i}:{v}" for i, v in tel.all_rc.items()))
                last = dict(tel.all_rc)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass


def switch_is_on(tel, currently_on):
    """Switch state with hysteresis; stale or missing RC data counts as OFF."""
    if tel.rc_pwm is None or time.time() - tel.rc_stamp > RC_STALE_S:
        return False
    if currently_on:
        return tel.rc_pwm >= RC_OFF_BELOW
    return tel.rc_pwm > RC_ON_ABOVE


def open_segment(n):
    folder = os.path.join(OUTPUT_DIR, f"seg_{n:02d}")
    os.makedirs(folder, exist_ok=True)
    fh = open(os.path.join(folder, "rec_metadata.csv"), "w", newline="")
    w = csv.writer(fh)
    w.writerow(["filename", "altitude_m", "heading_deg", "lat", "lon",
                "unix_time", "fix_type", "satellites", "low_sat_flag"])
    return folder, fh, w


def main():
    from pi_camera import PiCamera

    tel = Telemetry(connect())

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cam = PiCamera(CAMERA_SIZE, fps=10)       # runs fast so the switch is read often

    period = 1.0 / RECORD_FPS
    recording = False
    seg = 0
    folder = fh = writer = None
    n_in_seg = 0
    total, skipped = 0, 0
    next_t = time.time()
    last_status = 0.0

    print(f"Ready. Waiting for switch on RC channel {RC_CHANNEL} "
          f"(ON above {RC_ON_ABOVE}). Ctrl+C to quit.")
    try:
        while True:
            tel.poll()
            frame = cam.capture_array()       # BGR image
            now = time.time()                  # which is what OpenCV expects

            want = switch_is_on(tel, recording)

            if want and not recording:
                seg += 1
                folder, fh, writer = open_segment(seg)
                n_in_seg = 0
                recording = True
                next_t = time.time()
                print(f"\n>>> RECORDING segment {seg} -> {folder}/")
            elif not want and recording:
                fh.close()
                recording = False
                print(f"<<< STOPPED segment {seg}: {n_in_seg} frames saved")
                continue

            if not recording:
                if now - last_status > 2.0:
                    last_status = now
                    print(f"  waiting: channel {RC_CHANNEL} = {tel.rc_pwm} "
                          f"(needs > {RC_ON_ABOVE} to start)   "
                          f"GPS fix {tel.fix_type}, sats {tel.sats}")
                continue

            if shutil.disk_usage(OUTPUT_DIR).free / 1e9 < MIN_FREE_GB:
                print("!!! Disk almost full - stopping the recording")
                fh.close()
                recording = False
                break

            # The camera keeps running at full speed (so every frame we save is
            # fresh and the switch is checked many times a second); we only SAVE
            # a frame when the next save time has arrived.
            if now < next_t:
                continue
            next_t += period
            if next_t < now:                  # fell behind: don't try to catch up
                next_t = now + period

            if not tel.ready() or now - tel.stamp > MAX_TELEMETRY_AGE_S:
                skipped += 1
                continue

            alt = TRUE_AGL_OVERRIDE_M if TRUE_AGL_OVERRIDE_M is not None else tel.rel_alt
            n_in_seg += 1
            total += 1
            name = f"rec_{n_in_seg:06d}.jpg"
            cv2.imwrite(os.path.join(folder, name), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            low = int(tel.sats is not None and tel.sats < MIN_SATELLITES)
            writer.writerow([name, f"{alt:.2f}", f"{tel.heading:.1f}",
                             f"{tel.lat:.8f}", f"{tel.lon:.8f}", f"{now:.3f}",
                             tel.fix_type, tel.sats, low])
            if n_in_seg % 10 == 0:
                fh.flush()
                print(f"  seg {seg}: {n_in_seg} frames  alt {alt:.1f} m  "
                      f"hdg {tel.heading:.0f}  sats {tel.sats}")
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        if fh and not fh.closed:
            fh.close()
        cam.stop()
        print(f"\nSegments: {seg}, frames saved: {total}, "
              f"skipped (stale telemetry): {skipped}")
        print(f"Files are in '{OUTPUT_DIR}/seg_XX/'. Run calibration from inside one "
              "segment folder at a time.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "monitor":
        monitor()
    else:
        main()
