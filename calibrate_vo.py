"""
VO Calibration Script
=============================================================
Runs entirely on YOUR machine. Uses your extracted flight frames +
airdata.com CSV to find the best SCALE_CORRECTION_FACTOR for
visual_odometry.py.

HOW IT WORKS:
  1. Loads your frame sequence (from extract_frames.py's output)
  2. Loads the airdata CSV (real GPS/altitude/heading over time)
  3. You tell it the real-world date/time the video recording started
  4. It matches each frame to its nearest telemetry row by timestamp
  5. Runs VO between EVERY pair of consecutive frames, accumulating an
     estimated path using a range of different correction factors
  6. Compares each candidate path against the REAL GPS path
  7. Reports which correction factor produced the closest match

Only the FINAL RESULTS (not your frames/CSV) need to be shared - this
runs and stays on your computer.
"""

import os
import csv
import math
from datetime import datetime, timedelta

import cv2
import numpy as np

from visual_odometry import (
    estimate_frame_displacement,
    calculate_scale,
    update_position,
)

# =============================================================
# CONFIG - edit these for your data
# =============================================================

FRAMES_FOLDER = "calibration_frames"
FRAME_TIMESTAMPS_CSV = "frame_timestamps.csv"      # from extract_frames.py
AIRDATA_CSV = "flight_telemetry.csv"                # rename your airdata export to this, or edit this path

# The exact real-world date/time (UTC) your video recording STARTED.
# This is critical - it's what lets us line up "seconds into video" with
# "real GPS timestamp." Check your video file's creation time, or note
# it manually next time you record (e.g. start a stopwatch/phone clock
# alongside pressing record).
VIDEO_START_UTC = "2026-09-03 06:04:31"   # CONFIRMED via isVideo flag transition (0->1)
                                            # in the flight telemetry - ground truth from the
                                            # flight controller, not an estimate.

# Candidate correction factors to test - the script will try each one and
# report which produces the best match against real GPS.
CANDIDATE_CORRECTION_FACTORS = [0.000160, 0.000170, 0.000178, 0.000183, 0.000187, 0.000190, 0.000195, 0.000200, 0.000210]

CAMERA_HORIZONTAL_FOV_DEG = 77.3  # DJI Air 2S, calculated horizontal FOV


# =============================================================
# Load and align data
# =============================================================

def load_airdata_csv(path):
    """Loads the airdata.com CSV into a list of telemetry rows."""
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        # Strip whitespace from column names so minor formatting quirks
        # in the exported CSV (like a stray leading space) don't cause
        # silent row-skipping.
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for row in reader:
            try:
                dt = datetime.strptime(row["datetime(utc)"], "%Y-%m-%d %H:%M:%S")
                rows.append({
                    "datetime": dt,
                    "elapsed_ms": float(row["time(millisecond)"]),
                    "lat": float(row["latitude"]),
                    "lon": float(row["longitude"]),
                    "altitude_ft": float(row["altitude(feet)"]),
                    "heading_deg": float(row["compass_heading(degrees)"]),
                })
            except (ValueError, KeyError):
                continue  # skip malformed rows
    return rows


def load_frame_timestamps(path):
    """Loads frame filenames + their seconds-into-video timestamps."""
    frames = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frames.append({
                "filename": row["filename"],
                "video_timestamp_sec": float(row["video_timestamp_sec"]),
            })
    return frames


def find_nearest_telemetry_by_elapsed_ms(target_elapsed_ms, telemetry_rows):
    """Finds the telemetry row closest to a target elapsed time in milliseconds -
    avoids the duplicate-match bug caused by second-truncated datetime strings."""
    return min(telemetry_rows, key=lambda r: abs(r["elapsed_ms"] - target_elapsed_ms))


def align_frames_to_telemetry(frames, telemetry_rows, video_start_utc_str):
    """Attaches the nearest real GPS/altitude/heading reading to each frame."""
    video_start_dt = datetime.strptime(video_start_utc_str, "%Y-%m-%d %H:%M:%S")

    start_telemetry_row = min(
        telemetry_rows, key=lambda r: abs((r["datetime"] - video_start_dt).total_seconds())
    )
    telemetry_start_ms = start_telemetry_row["elapsed_ms"]

    aligned = []
    for frame in frames:
        target_elapsed_ms = telemetry_start_ms + (frame["video_timestamp_sec"] * 1000)
        telemetry = find_nearest_telemetry_by_elapsed_ms(target_elapsed_ms, telemetry_rows)
        aligned.append({
            "filename": frame["filename"],
            "lat": telemetry["lat"],
            "lon": telemetry["lon"],
            "altitude_m": telemetry["altitude_ft"] * 0.3048,  # feet -> meters
            "heading_deg": telemetry["heading_deg"],
        })
    return aligned


# =============================================================
# Distance helper (for comparing paths)
# =============================================================

def haversine_distance_m(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


# =============================================================
# Run VO across the whole frame sequence with a given correction factor
# =============================================================

def run_vo_sequence(aligned_frames, correction_factor):
    """
    Runs VO frame-by-frame across the whole sequence, starting from the
    FIRST frame's real GPS position, accumulating an estimated path using
    ONLY vision + altitude + heading (not GPS) for every step after that.
    Returns the list of estimated (lat, lon) positions, one per frame.
    """
    estimated_path = [(aligned_frames[0]["lat"], aligned_frames[0]["lon"])]

    current_lat = aligned_frames[0]["lat"]
    current_lon = aligned_frames[0]["lon"]

    prev_frame_gray = cv2.imread(
        os.path.join(FRAMES_FOLDER, aligned_frames[0]["filename"]), cv2.IMREAD_GRAYSCALE
    )

    for i in range(1, len(aligned_frames)):
        curr_frame_gray = cv2.imread(
            os.path.join(FRAMES_FOLDER, aligned_frames[i]["filename"]), cv2.IMREAD_GRAYSCALE
        )

        displacement = estimate_frame_displacement(prev_frame_gray, curr_frame_gray)

        if displacement is None:
            # Not enough matches this step - hold position (no update)
            estimated_path.append((current_lat, current_lon))
            prev_frame_gray = curr_frame_gray
            continue

        altitude_m = aligned_frames[i]["altitude_m"]
        heading_deg = aligned_frames[i]["heading_deg"]

        # Terrain elevation stub = 0 for now (see visual_odometry.py notes on DEM)
        scale = calculate_scale(altitude_m, terrain_elevation_m=0.0, correction_factor=correction_factor)

        current_lat, current_lon = update_position(
            current_lat, current_lon,
            displacement["dx_px"], displacement["dy_px"],
            heading_deg, scale
        )

        estimated_path.append((current_lat, current_lon))
        prev_frame_gray = curr_frame_gray

    return estimated_path


def score_path_against_gps(estimated_path, aligned_frames):
    """
    Compares the VO-estimated path against the REAL GPS path (from
    telemetry), returning the average position error in meters across
    the whole sequence. Lower = better correction factor.
    """
    errors = []
    for (est_lat, est_lon), frame in zip(estimated_path, aligned_frames):
        real_lat, real_lon = frame["lat"], frame["lon"]
        error_m = haversine_distance_m(est_lat, est_lon, real_lat, real_lon)
        errors.append(error_m)
    return sum(errors) / len(errors), max(errors)


# =============================================================
# Main calibration routine
# =============================================================

def main():
    print("Loading frame timestamps...")
    frames = load_frame_timestamps(FRAME_TIMESTAMPS_CSV)
    print(f"Loaded {len(frames)} frames")

    print("Loading flight telemetry CSV...")
    telemetry_rows = load_airdata_csv(AIRDATA_CSV)
    print(f"Loaded {len(telemetry_rows)} telemetry rows")

    print(f"\nAligning frames to telemetry using video start time: {VIDEO_START_UTC}")
    aligned_frames = align_frames_to_telemetry(frames, telemetry_rows, VIDEO_START_UTC)

    print(f"\nTesting {len(CANDIDATE_CORRECTION_FACTORS)} candidate correction factors "
          f"across {len(aligned_frames)} frames...\n")

    results = []
    for factor in CANDIDATE_CORRECTION_FACTORS:
        print(f"Testing correction_factor = {factor} ...")
        estimated_path = run_vo_sequence(aligned_frames, factor)
        avg_error_m, max_error_m = score_path_against_gps(estimated_path, aligned_frames)
        results.append((factor, avg_error_m, max_error_m))
        print(f"  -> Average error: {avg_error_m:.1f}m, Max error: {max_error_m:.1f}m")

    results.sort(key=lambda r: r[1])  # sort by average error, best first

    print("\n=== RESULTS (best to worst) ===")
    print(f"{'Correction Factor':<20}{'Avg Error (m)':<18}{'Max Error (m)':<15}")
    for factor, avg_err, max_err in results:
        print(f"{factor:<20}{avg_err:<18.1f}{max_err:<15.1f}")

    best_factor = results[0][0]
    print(f"\n>>> BEST CORRECTION FACTOR: {best_factor}")
    print(f">>> Update SCALE_CORRECTION_FACTOR in visual_odometry.py to this value.")


if __name__ == "__main__":
    main()
