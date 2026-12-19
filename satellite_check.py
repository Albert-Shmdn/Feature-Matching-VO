"""
satellite_check.py - test the satellite matching on the ground, with frames you already recorded
==============================================================================================
Takes frames from your calibration flight (recording/seg_NN, which have real GPS), matches
them against the reference map index, and compares the position the satellite match gives
with the real GPS. No flight, no Pixhawk. It tells you:
  * does the reference map cover where you flew, and do the frames match it at all
  * how accurate a satellite fix is (median error, scatter)
  * the steady offset ("bias") between the satellite position and GPS, and the two lines to
    put into gps_denied_core.py to remove it

    python3 satellite_check.py recording/seg_01
    python3 satellite_check.py recording/seg_01 --every 4 --max 40
    python3 satellite_check.py recording/seg_01 --agl 200     # use 200 m instead of the recorded height

Writes satellite_check.csv (one row per frame tried). Each match takes a few seconds on the Pi.
"""
import argparse
import csv
import math
import os
import statistics
import sys

import cv2
import numpy as np

import gps_denied_core as core
from lens_undistort import load_undistorter


def segment_orientation(folder):
    path = os.path.join(folder, "orientation.txt")
    if os.path.exists(path):
        with open(path) as f:
            return f.read().strip() or "raw"
    return "raw"          # recordings made before orientation.txt existed are unrotated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segments", nargs="+")
    ap.add_argument("--every", type=int, default=5, help="try every Nth frame")
    ap.add_argument("--max", type=int, default=40, help="try at most this many frames")
    ap.add_argument("--agl", type=float, default=None, help="height to use instead of the recorded one")
    ap.add_argument("--index", default="satellite_reference_index.pkl")
    a = ap.parse_args()

    index = core.load_reference_index(a.index)
    gps = np.asarray(index["keypoint_gps"])
    lat_min, lat_max = gps[:, 0].min(), gps[:, 0].max()
    lon_min, lon_max = gps[:, 1].min(), gps[:, 1].max()
    print(f"Reference index: {len(gps)} features, {index['reference_gsd']:.4f} m/px")
    print(f"  features cover lat {lat_min:.6f}..{lat_max:.6f}, lon {lon_min:.6f}..{lon_max:.6f}")

    und = load_undistorter()
    if und is not None:
        core.CAMERA_HORIZONTAL_FOV_DEG = und.hfov_deg
        print(f"Lens calibration loaded: horizontal FOV {und.hfov_deg:.1f} deg")
    else:
        print("WARNING: no camera_calibration.npz - frames are used distorted.")

    orients = {s: segment_orientation(s) for s in a.segments}
    if len(set(orients.values())) > 1:
        sys.exit("These segments have different orientations (raw / rot180). Run them separately.")
    orientation = next(iter(orients.values()))
    offset = (core.CAMERA_MOUNTING_ROTATION_OFFSET_DEG_RAW + (180.0 if orientation == "rot180" else 0.0))
    offset = (offset + 180.0) % 360.0 - 180.0
    core.CAMERA_MOUNTING_ROTATION_OFFSET_DEG = offset
    print(f"Frames are '{orientation}': using rotation offset {offset:.1f} deg, "
          f"scale {core.SCALE_CORRECTION_FACTOR}, flip {core.FLIP_Y_AXIS}")

    rows = []
    for seg in a.segments:
        with open(os.path.join(seg, "rec_metadata.csv")) as f:
            for r in csv.DictReader(f):
                r["_path"] = os.path.join(seg, r["filename"])
                rows.append(r)
    inside = [r for r in rows
              if lat_min <= float(r["lat"]) <= lat_max and lon_min <= float(r["lon"]) <= lon_max]
    print(f"\n{len(rows)} frames, {len(inside)} of them are inside the area the map covers")
    if not inside:
        sys.exit("NONE of your frames are inside the map. The reference map does not cover where "
                 "you flew (or the map's corners are wrong). Check with reference_probe.py.")

    chosen = inside[::max(1, a.every)][:a.max]
    print(f"Trying {len(chosen)} frames (every {a.every}th, max {a.max})\n")
    print(f"{'frame':<18}{'alt':>6}{'hdg':>5}{'matches':>9}{'agree':>7}{'old_err':>9}{'new_err':>9}  verdict")

    results, rejected_errs, n_fail = [], [], 0      # results = ACCEPTED fixes only
    old_errs = []
    out = open("satellite_check.csv", "w", newline="")
    w = csv.writer(out)
    w.writerow(["frame", "alt_m", "heading", "matches", "inliers", "accepted", "reason",
                "north_err_m", "east_err_m", "err_m", "old_average_err_m"])

    def ne(lat_, lon_, lat0_, lon0_):
        n_ = (lat_ - lat0_) * 111320.0
        e_ = (lon_ - lon0_) * 111320.0 * math.cos(math.radians(lat0_))
        return n_, e_, math.hypot(n_, e_)

    for r in chosen:
        img = cv2.imread(r["_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if und is not None:
            img = und.apply(img, rotated=(orientation == "rot180"))
        alt = a.agl if a.agl is not None else float(r["altitude_m"])
        heading = float(r["heading_deg"])
        lat, lon = float(r["lat"]), float(r["lon"])
        matches = core.match_frame_to_reference(img, index, alt)
        if not matches:
            n_fail += 1
            print(f"{r['filename']:<18}{alt:6.0f}{heading:5.0f}{0:9d}   no matches at all")
            w.writerow([r["filename"], f"{alt:.0f}", f"{heading:.0f}", 0, 0, 0, "no matches",
                        "", "", "", ""])
            continue
        h, wd = img.shape
        gsd = core.calculate_gsd(alt, core.CAMERA_HORIZONTAL_FOV_DEG, wd)
        old = core.estimate_corrected_position(matches, wd, h, gsd, heading)     # plain average
        old_err = ne(old["lat"], old["lon"], lat, lon)[2] if old else float("nan")
        if old:
            old_errs.append(old_err)
        v = core.estimate_position_verified(matches, wd, h, index, heading)
        if v["accepted"]:
            clat, clon = core.remove_measured_bias(v["lat"], v["lon"])
            north, east, err = ne(clat, clon, lat, lon)
            results.append((north, east, err, len(matches)))
            verdict = "USED"
            new_txt = f"{err:9.1f}"
        else:
            north = east = err = float("nan")
            n_fail += 1
            if old:
                rejected_errs.append(old_err)
            verdict = "rejected: " + v["reason"]
            new_txt = "        -"
        print(f"{r['filename']:<18}{alt:6.0f}{heading:5.0f}{len(matches):9d}{v['inliers']:7d}"
              f"{old_err:9.1f}{new_txt}  {verdict}")
        w.writerow([r["filename"], f"{alt:.0f}", f"{heading:.0f}", len(matches), v["inliers"],
                    int(v["accepted"]), v["reason"],
                    "" if not v["accepted"] else f"{north:.2f}",
                    "" if not v["accepted"] else f"{east:.2f}",
                    "" if not v["accepted"] else f"{err:.2f}", f"{old_err:.2f}"])
    out.close()

    print("\n" + "=" * 60)
    tried = len(results) + n_fail
    print(f"Fixes accepted by the checks: {len(results)} of {tried} frames tried")
    if old_errs:
        print(f"OLD method (plain average of all matches): median error {statistics.median(old_errs):.1f} m "
              f"over {len(old_errs)} frames")
    if rejected_errs:
        print(f"  the {len(rejected_errs)} rejected fixes would have been off by a median of "
              f"{statistics.median(rejected_errs):.1f} m")
    if not results:
        print("No fix passed. Possible reasons: the map does not look like the camera view (different "
              "season/lighting), wrong height or field of view, too few features in the index, "
              "or the checks (SAT_MIN_INLIERS etc. in gps_denied_core.py) are too strict - look at the "
              "'agree' column above and the 'reason' in satellite_check.csv.")
        return
    norths = [x[0] for x in results]
    easts = [x[1] for x in results]
    errs = [x[2] for x in results]
    print(f"NEW method, accepted fixes - error vs real GPS: median {statistics.median(errs):.1f} m, mean {statistics.mean(errs):.1f} m, "
          f"worst {max(errs):.1f} m")
    bn, be = statistics.median(norths), statistics.median(easts)
    sn = statistics.pstdev(norths) if len(norths) > 1 else 0.0
    se = statistics.pstdev(easts) if len(easts) > 1 else 0.0
    print(f"Steady offset (bias): north {bn:+.1f} m, east {be:+.1f} m")
    print(f"Scatter around it:    north {sn:.1f} m, east {se:.1f} m")
    lat0 = float(chosen[0]["lat"])
    print("\nTo remove the steady offset, set these in gps_denied_core.py:")
    print(f"  MEASURED_BIAS_LAT_DEG = {bn / 111320.0:.8f}")
    print(f"  MEASURED_BIAS_LON_DEG = {be / (111320.0 * math.cos(math.radians(lat0))):.8f}")
    if max(sn, se) > 15:
        print("\nThe scatter is large (> 15 m), so a steady offset would not fix much. The fixes are "
              "inconsistent: check the height used, the rotation offset, the flip and the map.")
    elif max(abs(bn), abs(be)) < max(sn, se, 3.0):
        print("\nThe offset is small compared with the scatter, so there is little to correct.")
    print("Saved satellite_check.csv")


if __name__ == "__main__":
    main()
