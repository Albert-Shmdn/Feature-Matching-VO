"""
shadow_replay.py - run the whole pipeline again on a RECORDED shadow flight, on the ground.

    python3 shadow_replay.py                                  # newest run in shadow_logs/
    python3 shadow_replay.py shadow_logs/run_20261208_124823
    python3 shadow_replay.py shadow_logs/run_... --no-rotation-check
    python3 shadow_replay.py shadow_logs/run_... --every 2 --sat-every 3

What it does: reads the saved frames (frames/rec_*.jpg + rec_metadata.csv: height, heading, real GPS),
runs the same VO + satellite code as the flight program on them, and writes a new run folder in
shadow_replays/ with the same files as a real flight:
    shadow_map.png   your reference map with the true GPS path, VO only, VO + satellite, satellite fixes
    osm_map.html     the same on OpenStreetMap (copy to your PC, open in a browser)
    track.csv, satellite_fixes.csv, summary.txt

Use it after changing any setting (satellite checks, scale, rotation) to see the effect on the SAME flight
without flying. Frames were saved at 1 per second, so VO runs at 1 frame/s here (the real flight runs at 5),
which is a little rougher than the real thing.

--no-rotation-check   judge satellite fixes by their position only (see satellite_check.py for why)
--every N             use every Nth saved frame (default 1)
--sat-every N         try a satellite fix every N used frames (default 3)
"""
import argparse
import csv
import glob
import os
import sys

import cv2

import camera_orientation  # noqa: F401  (keeps the constants consistent with the live program)
import gps_denied_core as core
import gps_denied_run as run
import shadow_copilot as sc
from lens_undistort import load_undistorter


class FakeTel:
    lat = lon = rel_alt = heading = None
    fix_type, sats = 3, 12

    def fresh(self):
        return True


class FakeCam:
    def __init__(self, rotated):
        self.rotate_180 = rotated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default=None)
    ap.add_argument("--no-rotation-check", action="store_true")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--sat-every", type=int, default=3)
    ap.add_argument("--index", default="satellite_reference_index.pkl")
    a = ap.parse_args()

    if a.run is None:
        runs = [r for r in sorted(glob.glob("shadow_logs/run_*"))
                if os.path.exists(os.path.join(r, "frames", "rec_metadata.csv"))]
        if not runs:
            sys.exit("No runs with saved frames in shadow_logs/. Pass the run folder.")
        a.run = runs[-1]
    a.run = a.run.rstrip("/")
    frames_dir = os.path.join(a.run, "frames") if os.path.isdir(os.path.join(a.run, "frames")) else a.run
    meta_path = os.path.join(frames_dir, "rec_metadata.csv")
    if not os.path.exists(meta_path):
        sys.exit(f"No rec_metadata.csv in {frames_dir}")

    orient_file = os.path.join(frames_dir, "orientation.txt")
    orientation = open(orient_file).read().strip() if os.path.exists(orient_file) else "raw"
    offset = core.CAMERA_MOUNTING_ROTATION_OFFSET_DEG_RAW + (180.0 if orientation == "rot180" else 0.0)
    core.CAMERA_MOUNTING_ROTATION_OFFSET_DEG = (offset + 180.0) % 360.0 - 180.0
    print(f"Replaying {a.run}: frames are '{orientation}', rotation offset "
          f"{core.CAMERA_MOUNTING_ROTATION_OFFSET_DEG:.1f} deg, scale {core.SCALE_CORRECTION_FACTOR}, "
          f"flip {core.FLIP_Y_AXIS}")
    if a.no_rotation_check:
        core.SAT_MAX_ROTATION_ERR_DEG = None
        print("Rotation check is OFF (diagnostic).")

    with open(meta_path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows = rows[::max(1, a.every)]
    if len(rows) < 3:
        sys.exit("Too few frames to replay.")
    print(f"{len(rows)} frames to process")

    und = load_undistorter()
    if und is not None:
        core.CAMERA_HORIZONTAL_FOV_DEG = und.hfov_deg
    ref = core.load_reference_index(a.index)
    worker = run.CorrectionWorker(ref)

    # a virtual clock: every module sees the recorded time of the frame being processed
    clock = [float(rows[0]["unix_time"])]
    sc.time.time = lambda: clock[0]
    sc.LOG_ROOT = "shadow_replays"
    sc.SAVE_FRAMES = False
    run.SATELLITE_CORRECTION_INTERVAL = max(1, a.sat_every)
    run.MIN_CORRECTION_INTERVAL = 1
    os.makedirs(sc.LOG_ROOT, exist_ok=True)

    tel = FakeTel()
    r0 = rows[0]
    tel.lat, tel.lon = float(r0["lat"]), float(r0["lon"])
    tel.rel_alt, tel.heading = float(r0["altitude_m"]), float(r0["heading_deg"])
    cur = sc.Run(tel, FakeCam(orientation == "rot180"), und, worker, (tel.lat, tel.lon), clock[0])

    import time as _t
    for i, r in enumerate(rows):
        img = cv2.imread(os.path.join(frames_dir, r["filename"]))
        if img is None:
            continue
        clock[0] = float(r["unix_time"])
        tel.lat, tel.lon = float(r["lat"]), float(r["lon"])
        tel.rel_alt, tel.heading = float(r["altitude_m"]), float(r["heading_deg"])
        try:
            tel.fix_type, tel.sats = int(r["fix_type"]), int(r["satellites"])
        except (KeyError, ValueError):
            pass
        cur.step(img, clock[0])
        while worker.busy:                      # one satellite fix at a time, finished before the next frame
            _t.sleep(0.01)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(rows)} frames")
    cur.finish()


if __name__ == "__main__":
    main()
