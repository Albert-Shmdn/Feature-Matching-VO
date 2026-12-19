"""
VO Diagnostic - Per-Step Analysis
=============================================================
Instead of guessing correction factors and checking overall error, this
computes, for EVERY pair of consecutive frames:
  - The REAL distance traveled (from GPS telemetry)
  - The PIXEL displacement VO detected between those two frames
  - The correction factor that WOULD be needed to make VO match reality
    for that specific step

If these per-step "implied correction factors" are fairly consistent
(similar values across most steps), that tells us VO is behaving well
and we just need to find the right single constant.

If they're wildly inconsistent (some steps need a tiny factor, others need
a huge one), that tells us VO's pixel displacement itself is unreliable/
noisy on some frames - a matching quality problem, not a calibration
problem - and we should fix that before trusting any single factor.
"""

import os
import csv
import math
from datetime import datetime, timedelta

import cv2
import numpy as np

from visual_odometry import estimate_frame_displacement

FRAMES_FOLDER = "calibration_frames"
FRAME_TIMESTAMPS_CSV = "frame_timestamps.csv"
AIRDATA_CSV = "flight_telemetry.csv"
VIDEO_START_UTC = "2026-09-03 06:04:31"   # CONFIRMED via isVideo flag transition (0->1)
                                            # in the flight telemetry - this is ground truth
                                            # from the flight controller itself, not an estimate.
                                            # (Previous 06:05:04 value was WRONG - based on file
                                            # metadata that didn't match the real recording.)


def haversine_distance_m(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def load_airdata_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for row in reader:
            try:
                dt = datetime.strptime(row["datetime(utc)"], "%Y-%m-%d %H:%M:%S")
                rows.append({
                    "datetime": dt,
                    "elapsed_ms": float(row["time(millisecond)"]),  # sub-second precision
                    "lat": float(row["latitude"]),
                    "lon": float(row["longitude"]),
                    "altitude_ft": float(row["altitude(feet)"]),
                    "heading_deg": float(row["compass_heading(degrees)"]),
                })
            except (ValueError, KeyError):
                continue
    return rows


def load_frame_timestamps(path):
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
    """
    Finds the telemetry row closest to a target ELAPSED time (milliseconds),
    using the high-precision time(millisecond) column instead of the
    second-truncated datetime string. This avoids the duplicate-match bug
    where multiple frames within the same whole second all got matched to
    the same telemetry row (producing fake 0.00m 'real distance' values).
    """
    return min(telemetry_rows, key=lambda r: abs(r["elapsed_ms"] - target_elapsed_ms))


def align_frames_to_telemetry(frames, telemetry_rows, video_start_utc_str):
    video_start_dt = datetime.strptime(video_start_utc_str, "%Y-%m-%d %H:%M:%S")

    # Find which telemetry row corresponds to the video's start moment,
    # then use ITS elapsed_ms as our reference zero-point - lets us convert
    # "seconds into video" into "elapsed_ms in telemetry" precisely.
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
            "altitude_m": telemetry["altitude_ft"] * 0.3048,
            "heading_deg": telemetry["heading_deg"],
        })
    return aligned


def main():
    print("Loading data...")
    frames = load_frame_timestamps(FRAME_TIMESTAMPS_CSV)
    telemetry_rows = load_airdata_csv(AIRDATA_CSV)
    aligned_frames = align_frames_to_telemetry(frames, telemetry_rows, VIDEO_START_UTC)
    print(f"Loaded {len(frames)} frames, {len(telemetry_rows)} telemetry rows\n")

    prev_frame_gray = cv2.imread(os.path.join(FRAMES_FOLDER, aligned_frames[0]["filename"]), cv2.IMREAD_GRAYSCALE)

    print(f"{'Step':<6}{'Real dist (m)':<16}{'Pixel disp':<14}{'Altitude (m)':<14}{'Implied factor':<16}{'Matches':<10}")

    implied_factors = []
    real_distances = []

    for i in range(1, len(aligned_frames)):
        curr_frame_gray = cv2.imread(os.path.join(FRAMES_FOLDER, aligned_frames[i]["filename"]), cv2.IMREAD_GRAYSCALE)

        real_dist_m = haversine_distance_m(
            aligned_frames[i - 1]["lat"], aligned_frames[i - 1]["lon"],
            aligned_frames[i]["lat"], aligned_frames[i]["lon"]
        )

        displacement = estimate_frame_displacement(prev_frame_gray, curr_frame_gray)

        if displacement is None:
            print(f"{i:<6}{real_dist_m:<16.2f}{'NO MATCH':<14}{'-':<14}{'-':<16}{'-':<10}")
            prev_frame_gray = curr_frame_gray
            continue

        pixel_disp_magnitude = math.sqrt(displacement["dx_px"] ** 2 + displacement["dy_px"] ** 2)
        altitude_m = aligned_frames[i]["altitude_m"]  # using real telemetry altitude again -
                                                        # the actual bug was timestamp precision, not MSL/AGL

        # Implied correction factor: what factor WOULD make scale * pixel_disp = real_dist_m
        # scale = altitude * factor  (terrain elevation stub = 0)
        # real_dist_m = scale * pixel_disp_magnitude
        # => factor = real_dist_m / (altitude_m * pixel_disp_magnitude)
        if altitude_m > 0 and pixel_disp_magnitude > 0:
            implied_factor = real_dist_m / (altitude_m * pixel_disp_magnitude)
            implied_factors.append(implied_factor)
            real_distances.append(real_dist_m)
            print(f"{i:<6}{real_dist_m:<16.2f}{pixel_disp_magnitude:<14.2f}{altitude_m:<14.2f}"
                  f"{implied_factor:<16.6f}{displacement['num_matches']:<10}")
        else:
            print(f"{i:<6}{real_dist_m:<16.2f}{pixel_disp_magnitude:<14.2f}{altitude_m:<14.2f}"
                  f"{'N/A (zero)':<16}{displacement['num_matches']:<10}")

        prev_frame_gray = curr_frame_gray

    if implied_factors:
        implied_factors = np.array(implied_factors)
        print(f"\n=== Implied Correction Factor Statistics (ALL steps) ===")
        print(f"Mean:   {implied_factors.mean():.6f}")
        print(f"Median: {np.median(implied_factors):.6f}")
        print(f"Std Dev:{implied_factors.std():.6f}")
        print(f"Min:    {implied_factors.min():.6f}")
        print(f"Max:    {implied_factors.max():.6f}")

        # Filter out steps with very small real-world movement - dividing by
        # a near-zero real distance amplifies noise into huge, meaningless
        # implied-factor values (e.g. a momentary slow-down, turn, or hover
        # mid-flight). Only trust steps with clear, substantial movement.
        MIN_REAL_DIST_FOR_TRUST_M = 2.0
        trusted_factors = np.array([
            f for f, d in zip(implied_factors, real_distances) if d >= MIN_REAL_DIST_FOR_TRUST_M
        ])

        if len(trusted_factors) > 0:
            print(f"\n=== Implied Correction Factor Statistics "
                  f"(TRUSTED steps only, real_dist >= {MIN_REAL_DIST_FOR_TRUST_M}m) ===")
            print(f"Steps used: {len(trusted_factors)} / {len(implied_factors)}")
            print(f"Mean:   {trusted_factors.mean():.6f}")
            print(f"Median: {np.median(trusted_factors):.6f}")
            print(f"Std Dev:{trusted_factors.std():.6f}")
            print(f"\n>>> RECOMMENDED SCALE_CORRECTION_FACTOR: {np.median(trusted_factors):.6f}")

        print(f"\nIf Std Dev is large relative to the Mean, the per-step values")
        print(f"are inconsistent - meaning VO's pixel displacement itself is")
        print(f"noisy/unreliable on some frames, not just needing a different constant.")


if __name__ == "__main__":
    main()
