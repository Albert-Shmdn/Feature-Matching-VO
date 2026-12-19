"""
Calibrate Scale Factor for 4K Footage
=============================================================
The original SCALE_CORRECTION_FACTOR (0.000183) was calibrated on 1080p
footage - this flight was recorded at 4K (double the pixel width), so the
same real-world movement produces different-sized pixel displacements,
and the constant doesn't transfer directly. This computes a 4K-specific
implied factor using the same method as the original calibration, on
this flight's own real GPS data.
"""

import cv2
import csv
import math
import statistics

from visual_odometry import estimate_frame_displacement

METADATA_CSV = "frames_80_metadata.csv"


def haversine_distance_m(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def main():
    with open(METADATA_CSV, "r") as f:
        reader = csv.DictReader(f)
        frames = list(reader)

    print(f"Loaded {len(frames)} frames")

    sample_frame = cv2.imread(frames[0]["filename"])
    print(f"Frame resolution: {sample_frame.shape[1]} x {sample_frame.shape[0]}\n")

    prev_gray = cv2.imread(frames[0]["filename"], cv2.IMREAD_GRAYSCALE)

    implied_factors = []

    print(f"{'Step':<6}{'Real dist (m)':<16}{'Pixel disp':<14}{'Altitude (m)':<14}{'Implied factor':<16}")

    for i in range(1, len(frames)):
        curr_gray = cv2.imread(frames[i]["filename"], cv2.IMREAD_GRAYSCALE)
        displacement = estimate_frame_displacement(prev_gray, curr_gray)

        real_dist_m = haversine_distance_m(
            float(frames[i - 1]["lat"]), float(frames[i - 1]["lon"]),
            float(frames[i]["lat"]), float(frames[i]["lon"])
        )

        if displacement is None:
            prev_gray = curr_gray
            continue

        pixel_disp = math.sqrt(displacement["dx_px"] ** 2 + displacement["dy_px"] ** 2)
        altitude_m = float(frames[i]["altitude_m"])

        # Skip near-zero-movement steps - dividing by a tiny pixel_disp or
        # real_dist amplifies noise into meaningless outliers (same lesson
        # learned during the original calibration)
        if pixel_disp > 3.0 and real_dist_m > 2.0:
            implied_factor = real_dist_m / (altitude_m * pixel_disp)
            implied_factors.append(implied_factor)
            print(f"{i:<6}{real_dist_m:<16.2f}{pixel_disp:<14.2f}{altitude_m:<14.1f}{implied_factor:<16.6f}")

        prev_gray = curr_gray

    if implied_factors:
        median_factor = statistics.median(implied_factors)
        mean_factor = statistics.mean(implied_factors)
        stdev = statistics.stdev(implied_factors)
        print(f"\n=== 4K-specific implied factor ===")
        print(f"Median: {median_factor:.6f}")
        print(f"Mean:   {mean_factor:.6f}")
        print(f"StdDev: {stdev:.6f}")
        print(f"\nCompare to current SCALE_CORRECTION_FACTOR = 0.000183 (1080p-calibrated)")
        print(f"Ratio: {median_factor / 0.000183:.2f}x")
        print(f"\n>>> Use this median value as SCALE_CORRECTION_FACTOR when processing 4K footage.")
    else:
        print("\nNo usable steps found.")


if __name__ == "__main__":
    main()
