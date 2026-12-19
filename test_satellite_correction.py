"""
Satellite Correction - Test Script
=============================================================
Tests the satellite correction module on a single real photo captured
over your reference map's coverage area.

BEFORE RUNNING:
  1. Make sure you've already run build_reference_index.py once (creates
     satellite_reference_index.pkl)
  2. Put your test photo in this folder
  3. Fill in the known altitude/heading below (from your flight telemetry)
  4. (Optional) Fill in the REAL GPS coordinate if you know it, to check
     how accurate the correction was
"""

import cv2
from satellite_correction import (
    load_reference_index,
    match_frame_to_reference,
    estimate_corrected_position,
)
import math

# -------------------------------------------------------------
# CONFIG - edit these for your test photo
# -------------------------------------------------------------

TEST_PHOTO_PATH = "test_photo_5.jpg"

KNOWN_ALTITUDE_M = 224.0     # CONFIRMED true AGL (pilot-reported), NOT the MSL value
                              # from telemetry (~1027m) - calculate_gsd() needs true height
                              # above ground, so always use AGL here, never raw MSL altitude.
KNOWN_HEADING_DEG = 40.7     # from test_photos_metadata.csv, test_photo_1 row

REAL_LAT =24.7913701047       # from test_photos_metadata.csv, for checking accuracy
REAL_LON = 93.9651506612481

def haversine_distance_m(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


if __name__ == "__main__":
    print("Loading reference index...")
    reference_index = load_reference_index()
    print(f"Reference index has {len(reference_index['keypoint_gps'])} features\n")

    print(f"Loading test photo: {TEST_PHOTO_PATH}")
    test_frame = cv2.imread(TEST_PHOTO_PATH, cv2.IMREAD_GRAYSCALE)
    if test_frame is None:
        raise FileNotFoundError(f"Could not load {TEST_PHOTO_PATH}")

    frame_height, frame_width = test_frame.shape

    print(f"Matching against reference (altitude={KNOWN_ALTITUDE_M}m)...")
    matches = match_frame_to_reference(test_frame, reference_index, KNOWN_ALTITUDE_M)
    print(f"Found {len(matches)} good matches")

    if len(matches) == 0:
        print("\nNo matches found at all - either this photo isn't within the")
        print("reference map's coverage, or the scale/appearance is too different.")
        exit()

    # GSD for this photo, needed to convert matched-keypoint pixel offsets to meters
    from satellite_correction import calculate_gsd, CAMERA_HORIZONTAL_FOV_DEG
    current_gsd = calculate_gsd(KNOWN_ALTITUDE_M, CAMERA_HORIZONTAL_FOV_DEG, frame_width)

    correction = estimate_corrected_position(
        matches, frame_width, frame_height, current_gsd, KNOWN_HEADING_DEG
    )

    if correction is None:
        print(f"\nOnly {len(matches)} matches found - below the minimum threshold to trust a fix.")
        exit()

    print(f"\n>>> RAW CORRECTED GPS POSITION: {correction['lat']:.6f}, {correction['lon']:.6f}")
    print(f">>> Matches used: {correction['num_matches']}")
    print(f">>> Agreement (lower = more consistent matches): {correction['agreement_std_deg']:.8f} degrees")

    from satellite_correction import remove_measured_bias
    bias_corrected_lat, bias_corrected_lon = remove_measured_bias(correction["lat"], correction["lon"])
    print(f">>> BIAS-CORRECTED GPS POSITION: {bias_corrected_lat:.6f}, {bias_corrected_lon:.6f}")

    if REAL_LAT is not None and REAL_LON is not None:
        raw_error_m = haversine_distance_m(correction["lat"], correction["lon"], REAL_LAT, REAL_LON)
        bias_corrected_error_m = haversine_distance_m(bias_corrected_lat, bias_corrected_lon, REAL_LAT, REAL_LON)
        print(f"\n>>> Error BEFORE bias correction: {raw_error_m:.1f} meters")
        print(f">>> Error AFTER bias correction:  {bias_corrected_error_m:.1f} meters")
