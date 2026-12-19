"""
Recalibrate Satellite Correction Bias for This Area
=============================================================
The original MEASURED_BIAS_LAT/LON_DEG constants were calibrated on a
different flight/area - this recalibrates them specifically for THIS
flight's reference map area, reusing frames you already have (with known
real GPS from frames_80_metadata.csv) instead of capturing new photos.
"""

import cv2
import csv

from satellite_correction import (
    load_reference_index, match_frame_to_reference,
    estimate_corrected_position, calculate_gsd, CAMERA_HORIZONTAL_FOV_DEG,
)

METADATA_CSV = "frames_80_metadata.csv"

# Test a spread of frames across the flight, not just the start - gives a
# more representative bias estimate across the whole reference map area
TEST_FRAME_INDICES = [5, 15, 25, 35, 45, 55, 65, 75]


def main():
    with open(METADATA_CSV, "r") as f:
        reader = csv.DictReader(f)
        frames = list(reader)

    print("Loading reference index...")
    reference_index = load_reference_index()

    lat_offsets = []
    lon_offsets = []

    print(f"\n{'Frame':<22}{'Matches':<10}{'Raw lat':<14}{'Raw lon':<14}{'Real lat':<14}{'Real lon':<14}")

    for idx in TEST_FRAME_INDICES:
        if idx >= len(frames):
            continue
        frame_data = frames[idx]
        filename = frame_data["filename"]
        altitude_m = float(frame_data["altitude_m"])
        heading_deg = float(frame_data["heading_deg"])
        real_lat = float(frame_data["lat"])
        real_lon = float(frame_data["lon"])

        test_frame = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
        if test_frame is None:
            print(f"{filename:<22} Could not load file, skipping")
            continue

        matches = match_frame_to_reference(test_frame, reference_index, altitude_m)
        if len(matches) == 0:
            print(f"{filename:<22} No matches found, skipping")
            continue

        frame_height, frame_width = test_frame.shape
        current_gsd = calculate_gsd(altitude_m, CAMERA_HORIZONTAL_FOV_DEG, frame_width)
        correction = estimate_corrected_position(
            matches, frame_width, frame_height, current_gsd, heading_deg
        )

        if correction is None:
            print(f"{filename:<22} Not enough matches for a confident fix, skipping")
            continue

        print(f"{filename:<22}{len(matches):<10}{correction['lat']:<14.6f}{correction['lon']:<14.6f}"
              f"{real_lat:<14.6f}{real_lon:<14.6f}")

        lat_offsets.append(correction["lat"] - real_lat)
        lon_offsets.append(correction["lon"] - real_lon)

    if lat_offsets:
        avg_lat_offset = sum(lat_offsets) / len(lat_offsets)
        avg_lon_offset = sum(lon_offsets) / len(lon_offsets)

        print(f"\n=== New bias for THIS reference map area ===")
        print(f"Based on {len(lat_offsets)} test frames")
        print(f"MEASURED_BIAS_LAT_DEG = {avg_lat_offset:.6f}")
        print(f"MEASURED_BIAS_LON_DEG = {avg_lon_offset:.6f}")
        print(f"\nUpdate these two lines in satellite_correction.py")
    else:
        print("\nNo usable frames found - could not calibrate.")


if __name__ == "__main__":
    main()
