"""
Visual Odometry - Test / Demo Script
=============================================================
Shows visual_odometry.py actually being used, end-to-end, on two real
consecutive photos - so you can see what it does before wiring it into
a live flight loop.

HOW TO TEST THIS ON YOUR OWN:
Take two photos a few seconds apart, from roughly the same height, moving
in a straight line between them (walking with your phone held flat and
pointing down works fine for a bench test - doesn't need to be a real
drone flight). Save them as frame1.png and frame2.png in this same folder.
"""

from visual_odometry import (
    estimate_frame_displacement,
    calculate_scale,
    update_position,
    get_terrain_elevation_m,
)
import cv2

# -------------------------------------------------------------
# CONFIG - edit these for your test
# -------------------------------------------------------------

FRAME1_PATH = "frame1.png"
FRAME2_PATH = "frame2.png"

# Starting position (wherever frame1 was taken) - use a real GPS coordinate
# if you have one (e.g. from your phone), so the output is meaningful.
START_LAT = 24.796411
START_LON = 93.952881

# Current flight conditions at the time frame2 was taken
BAROMETRIC_ALTITUDE_M = 125.0   # from your barometer
CURRENT_YAW_DEG = 0.0           # heading: 0 = North, 90 = East, etc.

# -------------------------------------------------------------
# Run the test
# -------------------------------------------------------------

if __name__ == "__main__":
    print("Loading frames...")
    frame1 = cv2.imread(FRAME1_PATH, cv2.IMREAD_GRAYSCALE)
    frame2 = cv2.imread(FRAME2_PATH, cv2.IMREAD_GRAYSCALE)

    if frame1 is None:
        raise FileNotFoundError(f"Could not load {FRAME1_PATH}")
    if frame2 is None:
        raise FileNotFoundError(f"Could not load {FRAME2_PATH}")

    print("Estimating displacement between frame1 and frame2...")
    displacement = estimate_frame_displacement(frame1, frame2)

    if displacement is None:
        print("\nCould not estimate displacement - not enough matches between frames.")
        print("Try frames that are closer together in time/space (more overlap).")
        exit()

    print(f"\nPixel displacement: dx={displacement['dx_px']:.2f}, dy={displacement['dy_px']:.2f}")
    print(f"Matches used: {displacement['num_matches']}")

    # --- Terrain elevation (STUB - returns 0 until you wire up a real DEM) ---
    terrain_elev = get_terrain_elevation_m(START_LAT, START_LON)
    print(f"\nTerrain elevation used: {terrain_elev}m (STUB VALUE - not a real DEM lookup yet)")

    # --- Scale ---
    scale = calculate_scale(BAROMETRIC_ALTITUDE_M, terrain_elev)
    print(f"Scale factor: {scale:.6f} (using UNCALIBRATED placeholder correction factor - "
          f"see SCALE_CORRECTION_FACTOR in visual_odometry.py)")

    # --- Position update ---
    new_lat, new_lon = update_position(
        START_LAT, START_LON,
        displacement["dx_px"], displacement["dy_px"],
        CURRENT_YAW_DEG, scale,
        terrain_elevation_m=terrain_elev
    )

    print(f"\n--- Result ---")
    print(f"Starting position: {START_LAT:.6f}, {START_LON:.6f}")
    print(f"Estimated new position: {new_lat:.6f}, {new_lon:.6f}")
    print(f"\nNOTE: This position estimate is NOT yet accurate/trustworthy - the")
    print(f"SCALE_CORRECTION_FACTOR is an uncalibrated placeholder and terrain")
    print(f"elevation is a stub. This script is for confirming the PIPELINE runs")
    print(f"correctly end-to-end, not for trusting the actual numbers yet.")
