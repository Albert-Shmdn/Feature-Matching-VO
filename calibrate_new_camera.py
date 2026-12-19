"""
calibrate_new_camera.py  -  calibrate scale, rotation and axis flip from a flight
=============================================================
Uses the frames + GPS recorded by record_calibration_switch.py.

    python3 calibrate_new_camera.py recording/seg_01 recording/seg_02 ...
    python3 calibrate_new_camera.py            # = every recording/seg_* folder

What it does
  1. Reads each segment's rec_metadata.csv and frames (ignores frames marked as
     having too few satellites).
  2. Runs visual odometry between consecutive frames (same half-size VO as the
     live program, so the numbers match what the live program will do).
  3. Chooses the axis flip (True/False) whose rotation estimates agree best,
     and computes the camera mounting rotation offset.
  4. Computes SCALE_CORRECTION_FACTOR (median over good frame pairs).
  5. CHECK: dead-reckons each segment from its first GPS position with the new
     constants and shows how far the VO-only track ends up from the real GPS.
  6. Prints the three lines to paste into gps_denied_core.py and saves
     calibration_result.txt.

Use ONLY segments that are straight, level, constant-height flying (plus gentle
turns). Don't include take-off, landing or sharp maneuvers.
"""

import csv
import glob
import math
import os
import statistics
import sys

import cv2

import gps_denied_core as core
from lens_undistort import load_undistorter

UNDISTORTER = None            # set in main() if camera_calibration.npz exists

# =============================================================
# SETTINGS
# =============================================================

VO_DOWNSCALE = 0.5            # must match VO_DOWNSCALE in gps_denied_run.py

# True height above ground for the flight, e.g. 200.0. None = use the altitude
# column from the CSV (height above the takeoff point).
ALTITUDE_OVERRIDE_M = None

# Compare every Nth frame instead of every frame. At 1 fps and a few m/s the
# GPS step is only ~3 m, which is about the size of the GPS noise itself, so the
# scale comes out very noisy. 4 means "use frames 0,4,8,..." (about 4x the step).
FRAME_STEP = 4

# Ignore frames whose recorded altitude is below this (drops the climb to
# working height). None = keep all. Example: 190.0 for a 200 m flight.
MIN_RECORDED_ALT_M = None

MIN_REAL_DIST_M = 2.0         # ignore pairs where the GPS says we barely moved
MIN_PIXEL_DISP = 3.0          # ignore pairs where VO found almost no movement
MAX_HEADING_CHANGE_DEG = 6.0  # ignore pairs taken during a sharper turn than this
MAX_REAL_SPEED_JUMP = 3.0     # drop pairs whose real step is > 3x the median step


# =============================================================
# Loading
# =============================================================

def load_segment(folder):
    path = os.path.join(folder, "rec_metadata.csv")
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("low_sat_flag", "0") not in ("0", "", None):
                continue
            rows.append(r)
    alts = [float(r["altitude_m"]) for r in rows]
    if alts:
        print(f"  {folder}: recorded altitude min {min(alts):.0f} / "
              f"median {statistics.median(alts):.0f} / max {max(alts):.0f} m")
    if MIN_RECORDED_ALT_M is not None:
        rows = [r for r in rows if float(r["altitude_m"]) >= MIN_RECORDED_ALT_M]
    if FRAME_STEP > 1:
        rows = rows[::FRAME_STEP]
    return rows


def segment_orientation(folder):
    """'raw' or 'rot180', from orientation.txt written by the recorder.
    Recordings made before that file existed are raw (unrotated)."""
    path = os.path.join(folder, "orientation.txt")
    if os.path.exists(path):
        with open(path) as f:
            return f.read().strip() or "raw"
    return "raw"


def vo_between(img_a, img_b):
    k = VO_DOWNSCALE
    if k != 1.0:
        img_a = cv2.resize(img_a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        img_b = cv2.resize(img_b, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    d = core.estimate_frame_displacement(img_a, img_b)
    if d is None:
        return None
    return d["dx_px"] / k, d["dy_px"] / k, d["num_matches"]


def build_pairs(folder, rows):
    """One entry per consecutive frame pair with VO and real (GPS) movement."""
    pairs = []
    prev_img = None
    prev = None
    for i, r in enumerate(rows):
        img = cv2.imread(os.path.join(folder, r["filename"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            prev_img, prev = None, None
            continue
        if UNDISTORTER is not None:
            img = UNDISTORTER.apply(img, rotated=(segment_orientation(folder) == "rot180"))
        if prev_img is not None:
            vo = vo_between(prev_img, img)
            lat1, lon1 = float(prev["lat"]), float(prev["lon"])
            lat2, lon2 = float(r["lat"]), float(r["lon"])
            alt = ALTITUDE_OVERRIDE_M if ALTITUDE_OVERRIDE_M is not None \
                else float(r["altitude_m"])
            h1, h2 = float(prev["heading_deg"]), float(r["heading_deg"])
            pairs.append({
                "vo": vo,                      # (dx, dy, matches) or None
                "real_dist": core.haversine_distance_m(lat1, lon1, lat2, lon2),
                "real_bearing": core.haversine_bearing_deg(lat1, lon1, lat2, lon2),
                "heading": h2,
                "heading_change": abs((h2 - h1 + 180) % 360 - 180),
                "alt": alt,
                "lat1": lat1, "lon1": lon1, "lat2": lat2, "lon2": lon2,
            })
        prev_img, prev = img, r
        if (i + 1) % 20 == 0:
            print(f"    {folder}: {i + 1}/{len(rows)} frames processed")
    return pairs


# =============================================================
# Calibration maths
# =============================================================

def good_pairs(all_pairs):
    keep = [p for p in all_pairs
            if p["vo"] is not None
            and p["real_dist"] >= MIN_REAL_DIST_M
            and math.hypot(p["vo"][0], p["vo"][1]) >= MIN_PIXEL_DISP
            and p["heading_change"] <= MAX_HEADING_CHANGE_DEG]
    if len(keep) >= 5:
        med = statistics.median(p["real_dist"] for p in keep)
        keep = [p for p in keep if p["real_dist"] <= MAX_REAL_SPEED_JUMP * med]
    return keep


def rotation_estimates(pairs, flip_y):
    """Per-pair needed offsets (degrees) for a given flip choice, plus how tightly
    they agree (0..1, higher = more consistent) and the recommended offset."""
    vecs = []
    for p in pairs:
        dx, dy, _ = p["vo"]
        if flip_y:
            dy = -dy
        yaw = math.radians(p["heading"])
        east = dx * math.cos(yaw) - dy * math.sin(yaw)
        north = dx * math.sin(yaw) + dy * math.cos(yaw)
        vo_bearing = math.degrees(math.atan2(east, north)) % 360
        needed = (p["real_bearing"] - vo_bearing) % 360
        vecs.append((math.cos(math.radians(needed)), math.sin(math.radians(needed))))
    ax = sum(v[0] for v in vecs) / len(vecs)
    ay = sum(v[1] for v in vecs) / len(vecs)
    concentration = math.hypot(ax, ay)
    printed = math.degrees(math.atan2(ay, ax)) % 360
    if printed > 180:
        printed -= 360
    return -printed, concentration       # same sign convention as core.calibrate_rotation


def scale_estimate(pairs):
    implied = []
    for p in pairs:
        px = math.hypot(p["vo"][0], p["vo"][1])
        implied.append(p["real_dist"] / (p["alt"] * px))
    med = statistics.median(implied)
    q = statistics.quantiles(implied, n=4) if len(implied) >= 4 else [med, med, med]
    return med, (q[2] - q[0]) / med if med else float("nan"), len(implied)


def dead_reckon_check(segments_pairs):
    """VO-only track from each segment's first GPS point using the new constants."""
    print("\nCHECK - VO-only dead reckoning with the new constants:")
    for name, pairs in segments_pairs:
        if not pairs:
            continue
        lat, lon = pairs[0]["lat1"], pairs[0]["lon1"]
        dist_flown, errs = 0.0, []
        for p in pairs:
            dist_flown += p["real_dist"]
            if p["vo"] is not None:
                lat, lon = core.update_position(
                    lat, lon, p["vo"][0], p["vo"][1], p["heading"],
                    core.calculate_scale(p["alt"]))
            errs.append(core.haversine_distance_m(lat, lon, p["lat2"], p["lon2"]))
        pct = 100.0 * errs[-1] / dist_flown if dist_flown else float("nan")
        print(f"  {name}: flown {dist_flown:.0f} m, final error {errs[-1]:.1f} m "
              f"({pct:.1f}% of distance), mean error {sum(errs)/len(errs):.1f} m")


def print_pair_table(pairs):
    """One line per frame pair, so odd pairs are easy to spot, and saved as pairs_debug.csv."""
    print("\nPer-pair details (also saved to pairs_debug.csv):")
    print("   #  real_m  gps_brg  vo_px  matches  vo_dir  heading  implied_scale")
    with open("pairs_debug.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "real_m", "gps_bearing", "vo_px", "matches",
                    "vo_dir_deg", "heading", "implied_scale"])
        for i, p in enumerate(pairs):
            if p["vo"] is None:
                print(f"{i:4d}  {p['real_dist']:6.1f}  {p['real_bearing']:7.0f}   no VO result")
                w.writerow([i, round(p["real_dist"], 2), round(p["real_bearing"]), "", "", "", round(p["heading"]), ""])
                continue
            px = math.hypot(p["vo"][0], p["vo"][1])
            vdir = math.degrees(math.atan2(p["vo"][1], p["vo"][0]))
            impl = p["real_dist"] / (p["alt"] * px) if px > 0 else float("nan")
            print(f"{i:4d}  {p['real_dist']:6.1f}  {p['real_bearing']:7.0f}  {px:5.1f}  "
                  f"{p['vo'][2]:7d}  {vdir:6.0f}  {p['heading']:7.0f}  {impl:.6f}")
            w.writerow([i, round(p["real_dist"], 2), round(p["real_bearing"]), round(px, 1),
                        p["vo"][2], round(vdir), round(p["heading"]), f"{impl:.6f}"])


# =============================================================
# Main
# =============================================================

def main():
    global UNDISTORTER
    folders = sys.argv[1:] or sorted(glob.glob("recording/seg_*"))
    UNDISTORTER = load_undistorter()
    if UNDISTORTER is not None:
        core.CAMERA_HORIZONTAL_FOV_DEG = UNDISTORTER.hfov_deg
        print(f"Using lens calibration (camera_calibration.npz): frames are undistorted, "
              f"horizontal FOV {UNDISTORTER.hfov_deg:.1f} deg")
    else:
        print("No camera_calibration.npz found - using the raw, distorted frames. "
              "(Run lens_capture.py and lens_calibrate.py first for best results.)")
    if not folders:
        print("No segment folders found. Pass them as arguments, e.g. recording/seg_01")
        return

    orients = {f: segment_orientation(f) for f in folders if os.path.isdir(f)}
    for f, o in orients.items():
        print(f"  {f}: frame orientation = {o}")
    if len(set(orients.values())) > 1:
        print("ERROR: these segments were recorded with different orientations "
              "(raw and rot180). Their rotation offsets differ by 180 deg, so they "
              "cannot be calibrated together. Run them separately.")
        return
    orientation = next(iter(orients.values()), "raw")

    segments_pairs, all_pairs = [], []
    for folder in folders:
        rows = load_segment(folder)
        print(f"{folder}: {len(rows)} usable frames")
        if len(rows) < 3:
            print("  too few frames, skipped")
            continue
        pairs = build_pairs(folder, rows)
        segments_pairs.append((folder, pairs))
        all_pairs += pairs

    print_pair_table(all_pairs)
    gp = good_pairs(all_pairs)
    print(f"\nFrame pairs: {len(all_pairs)} total, {len(gp)} good "
          f"(moved >= {MIN_REAL_DIST_M} m, VO >= {MIN_PIXEL_DISP} px, "
          f"heading change <= {MAX_HEADING_CHANGE_DEG} deg)")
    if len(gp) < 20:
        print("WARNING: fewer than 20 good pairs - the result will be unreliable. "
              "Fly more straight, steady, slow legs over textured ground.")
    if len(gp) < 3:
        return

    # flip choice
    results = {}
    for flip in (True, False):
        off, conc = rotation_estimates(gp, flip)
        results[flip] = (off, conc)
        print(f"  flip_y={flip!s:5}: rotation offset {off:7.1f} deg, "
              f"agreement {conc:.2f}  (1.00 = perfectly consistent)")
    gap = abs(results[True][1] - results[False][1])
    if gap < 0.05:
        # When the drone always flies nose-first (travel direction = heading), a mirror
        # flip and a rotation look identical, so the data cannot tell them apart. An
        # unmirrored camera image needs flip_y=True with this code (as in the Air 2S
        # calibration), so use that unless the data clearly says otherwise.
        flip_best = True
        print("  NOTE: the two flip choices fit equally well. That happens when the "
              "drone only flies nose-first. Using FLIP_Y_AXIS = True (the project's "
              "convention for an unmirrored camera image). To really test it, include "
              "some movement where the travel direction differs from the heading "
              "(e.g. a leg flown sideways, or yawing while moving).")
    else:
        flip_best = max(results, key=lambda f: results[f][1])
    rot, conc = results[flip_best]

    scale, spread, n = scale_estimate(gp)

    core.FLIP_Y_AXIS = flip_best
    core.CAMERA_MOUNTING_ROTATION_OFFSET_DEG = rot
    core.SCALE_CORRECTION_FACTOR = scale

    print("\n" + "=" * 60)
    print("RESULT")
    print("=" * 60)
    print(f"  SCALE_CORRECTION_FACTOR = {scale:.6f}   "
          f"(from {n} pairs, spread (IQR/median) {100*spread:.0f}%)")
    print(f"  CAMERA_MOUNTING_ROTATION_OFFSET_DEG = {rot:.1f}   (agreement {conc:.2f})"
          f"   [frames: {orientation}]")
    raw_rot = rot if orientation == "raw" else (rot % 360.0) - 180.0
    print(f"  -> for gps_denied_core.py: CAMERA_MOUNTING_ROTATION_OFFSET_DEG_RAW = {raw_rot:.1f} "
          f"(its value for frames in raw sensor orientation; it adds 180 itself when "
          f"camera_orientation.ROTATE_180 is True)")
    print(f"  FLIP_Y_AXIS = {flip_best}")
    print("  Altitude used: " + (f"{ALTITUDE_OVERRIDE_M} m (override)"
                                if ALTITUDE_OVERRIDE_M is not None else "CSV altitude column"))

    dead_reckon_check(segments_pairs)

    with open("calibration_result.txt", "w") as f:
        f.write(f"SCALE_CORRECTION_FACTOR = {scale:.6f}\n")
        f.write(f"CAMERA_MOUNTING_ROTATION_OFFSET_DEG = {rot:.1f}\n")
        f.write(f"FLIP_Y_AXIS = {flip_best}\n")
        f.write(f"# pairs used: {n}, scale spread {100*spread:.0f}%, "
                f"rotation agreement {conc:.2f}, VO_DOWNSCALE {VO_DOWNSCALE}\n")
    print("\nSaved calibration_result.txt. Paste the three constants into "
          "gps_denied_core.py (and SCALE_CORRECTION_FACTOR/VO_DOWNSCALE must stay "
          "consistent with gps_denied_run.py).")


if __name__ == "__main__":
    main()
