"""
Visual Odometry (VO) - Frame-to-Frame Position Tracking
=============================================================
Based on: Mateos-Ramirez et al., "Visual Odometry in GPS-Denied Zones for
Fixed-Wing UAV..." (Appl. Sci. 2024, 14, 7420)

WHAT THIS DOES:
Tracks the drone's movement by comparing each new photo to the PREVIOUS
photo (not the satellite reference map). This is the "keep flying smoothly
between satellite fixes" layer - fast, lightweight, runs every frame.

HOW IT WORKS (matching the paper's method):
  1. Extract ORB features from two consecutive frames
  2. Match them, keep only matches below a distance threshold
  3. Find the two point clouds' centroids
  4. Compute the optimal rotation+translation between the point clouds
     using SVD (Kabsch/Procrustes algorithm) - NOT just "look at the center"
  5. Convert the pixel displacement into real-world meters using:
        scale = (altitude - terrain_elevation) * correction_factor
     (altitude from your barometer, terrain_elevation from a DEM - a Digital
     Elevation Model giving ground height at any lat/lon - correction_factor
     is a tunable constant you calibrate empirically, same as the paper)
  6. Rotate the displacement into real-world North/East directions using
     the yaw angle (from your Pixhawk's IMU/magnetometer)
  7. Add this displacement to the last known position to get a new estimate

This module does NOT talk to the satellite reference map at all - that's
a separate module (satellite correction) that periodically nudges this
running estimate back toward ground truth.
"""

import math
import cv2
import numpy as np


# =============================================================
# CONFIG
# =============================================================

ORB_NUM_FEATURES = 2000
MATCH_DISTANCE_THRESHOLD = 300   # Hamming distance cutoff - matches the paper's example threshold.
                                  # Lower = stricter/fewer matches. The paper notes this should be
                                  # tuned per application; they found 300 worked well for their case.
MIN_GOOD_MATCHES = 8              # need at least this many matches to trust a VO step

# Correction factor (delta in the paper's equation 6: scale = h * delta).
# This is NOT a physically-derived constant - the paper determined it
# empirically by running VO-only and tuning delta to minimize error against
# known GPS ground truth. You'll need to do the same: run this module during
# a flight where GPS is STILL available, compare VO's estimated position
# against the real GPS track, and adjust this value until they align well.
# Starting placeholder only - do not trust position accuracy until calibrated.
# Correction factor (delta in the paper's equation 6: scale = h * delta).
# CALIBRATED VALUE - determined empirically from a real 200m-AGL level
# calibration flight (DJI Air 2S, ~1003m MSL / 200m AGL), comparing VO's
# estimated displacement against real GPS ground truth across 117 trusted
# frame-pairs. Video alignment confirmed via the telemetry's own isVideo
# flag transition (ground truth, not estimated). Median implied factor:
# 0.000183, with a tight standard deviation (0.000024) indicating high
# consistency across the whole flight - a trustworthy result.
#
# NOTE: specific to this camera (DJI Air 2S, 77.3 deg FOV), this altitude
# range (~1000m MSL / 200m AGL), and ~0.5s frame interval. Re-calibrate if
# camera, altitude range, or frame rate changes significantly.
SCALE_CORRECTION_FACTOR = 0.000891  # Measured directly for the Sept 8th flight
                                      # (calibrate_scale_4k.py), despite matching
                                      # altitude/resolution/fps to the original
                                      # 1080p calibration - ~4.87x different, which
                                      # is unusual and worth investigating further
                                      # (see note below) before trusting this for
                                      # real, uncalibrated future flights.

# Corrects a consistent direction error in VO output caused by camera
# mounting orientation not matching the "image top = direction of travel"
# assumption. Start by testing 90.0 (based on the observed ~90-degree
# error) - if that overshoots/undershoots or points the wrong way, try
# -90.0 instead (direction of the needed rotation matters).
CAMERA_MOUNTING_ROTATION_OFFSET_DEG = -10.1  # RECALIBRATED after fixing the
                                              # window-mismatch bug in
                                              # extract_80_frames.py. The earlier
                                              # 117.5 value was calibrated against
                                              # MISMATCHED frame/telemetry data
                                              # (Window 4 vs Window 3) - not a real
                                              # physical mounting offset. This small,
                                              # ~10 degree value is far more physically
                                              # plausible for genuine camera mounting
                                              # tolerance. Sign applied per the
                                              # established rule: OFFSET = -printed_value
                                              # (yaw increase decreases bearing).

FLIP_Y_AXIS = True  # Confirmed necessary - a pure rotation offset alone did not
                     # generalize across flights with different headings, but WITH
                     # this flip the calibration became tight and consistent.
                     # This corrects a coordinate-handedness mismatch between image
                     # y-axis and real-world north/south sense.


# =============================================================
# Earth-distance helpers (for converting meters <-> lat/lon)
# =============================================================

def meters_to_latlon_offset(d_east_m, d_north_m, reference_lat):
    """
    Converts an East/North displacement in meters into a latitude/longitude
    OFFSET (not absolute position) - i.e. 'how much do lat/lon change for
    this many meters of movement, at this latitude'.

    This is a simpler stand-in for the paper's full UTM conversion (they use
    GDAL to project into UTM meters, add displacement, then project back).
    For most local-area VO (not spanning huge distances or crossing UTM zone
    boundaries), this direct approximation is accurate enough and avoids
    needing the GDAL dependency. If you later operate over very large areas,
    switching to true UTM projection (via GDAL or pyproj) would be worth it.
    """
    meters_per_deg_lat = 111320.0  # roughly constant everywhere
    meters_per_deg_lon = 111320.0 * math.cos(math.radians(reference_lat))

    d_lat = d_north_m / meters_per_deg_lat
    d_lon = d_east_m / meters_per_deg_lon

    return d_lat, d_lon


# =============================================================
# Core VO step: estimate movement between two consecutive frames
# =============================================================

def extract_and_match(frame1_gray, frame2_gray):
    """
    Extracts ORB features from both frames and matches them, keeping only
    matches below the distance threshold - directly following the paper's
    approach (simple threshold filter, not Lowe's ratio test, since this
    needs to run fast on modest hardware every frame).
    """
    orb = cv2.ORB_create(nfeatures=ORB_NUM_FEATURES)
    kp1, desc1 = orb.detectAndCompute(frame1_gray, None)
    kp2, desc2 = orb.detectAndCompute(frame2_gray, None)

    if desc1 is None or desc2 is None:
        return None, None, []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(desc1, desc2)

    good_matches = [m for m in matches if m.distance < MATCH_DISTANCE_THRESHOLD]

    return kp1, kp2, good_matches


def compute_centroid(points):
    """Centroid (average x,y position) of a set of 2D points - equation (1) in the paper."""
    return np.mean(points, axis=0)


def compute_rotation_translation(points1, points2):
    """
    Finds the optimal rotation and translation that best aligns points1 onto
    points2, using SVD (this is the Kabsch/Procrustes algorithm, matching
    equations (2)-(5) in the paper). This is more robust than just comparing
    centroids directly, because it properly accounts for the UAV's rotation
    between frames, not just its translation.

    Returns:
        R: 2x2 rotation matrix describing how the UAV rotated between frames
        translation: the [dx, dy] pixel displacement, AFTER accounting for rotation
    """
    centroid1 = compute_centroid(points1)
    centroid2 = compute_centroid(points2)

    # Center both point clouds at the origin
    centered1 = points1 - centroid1
    centered2 = points2 - centroid2

    # H matrix from equation (2): cross-covariance of the two point clouds
    H = centered1.T @ centered2

    # SVD - equation (3)
    U, S, Vt = np.linalg.svd(H)

    # Optimal rotation - equation (4)
    R = Vt.T @ U.T

    # Guard against reflection (a known SVD edge case - ensures a valid rotation,
    # not a mirror flip)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Translation (displacement) - equation (5)
    translation = centroid1 - (R @ centroid2)

    return R, translation


def estimate_frame_displacement(frame1_gray, frame2_gray):
    """
    Full VO step between two consecutive frames. Returns the pixel
    displacement (dx, dy) and number of good matches used, or None if
    there weren't enough good matches to trust the result.
    """
    kp1, kp2, good_matches = extract_and_match(frame1_gray, frame2_gray)

    if len(good_matches) < MIN_GOOD_MATCHES:
        print(f"VO WARNING: only {len(good_matches)} good matches "
              f"(need {MIN_GOOD_MATCHES}) - skipping this frame, "
              f"holding last known velocity/position")
        return None

    points1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    points2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

    R, translation = compute_rotation_translation(points1, points2)

    return {
        "dx_px": float(translation[0]),
        "dy_px": float(translation[1]),
        "rotation_matrix": R,
        "num_matches": len(good_matches),
    }


# =============================================================
# Scale calculation (pixel displacement -> real meters)
# =============================================================

def get_terrain_elevation_m(lat, lon, dem_lookup_function=None):
    """
    Returns terrain elevation (meters above sea level) at a given lat/lon,
    using a Digital Elevation Model (DEM) - matching equation (7) in the
    paper: h = altitude - terrain_elevation.

    You need a real DEM source for this to be meaningful - options:
      - SRTM data (free, ~30m resolution, download tiles for your area)
      - Open-Elevation API (free, simple HTTP lookup, needs internet)
      - A local DEM GeoTIFF file read via rasterio

    For now, this is a STUB returning 0 (sea level) - replace
    dem_lookup_function with a real implementation before trusting the
    scale calculation. Without real terrain elevation, this assumes flat
    ground at sea level, which will introduce error over hilly terrain -
    exactly the problem this paper's approach is designed to solve.
    """
    if dem_lookup_function is not None:
        return dem_lookup_function(lat, lon)
    return 0.0  # STUB - replace with real DEM lookup


def calculate_scale(barometric_altitude_m, terrain_elevation_m,
                     correction_factor=SCALE_CORRECTION_FACTOR):
    """
    Scale factor to convert pixel displacement into real-world meters.
    Matches equations (6)-(7) in the paper: s = h * delta, h = altitude - terrain_elevation.
    """
    height_above_ground = barometric_altitude_m - terrain_elevation_m
    scale = height_above_ground * correction_factor
    return scale


# =============================================================
# Position update (accumulate displacement into a running GPS estimate)
# =============================================================

def update_position(current_lat, current_lon, dx_px, dy_px, yaw_deg, scale,
                     terrain_elevation_m=0.0, dem_lookup_function=None):
    """
    Converts a pixel displacement into a real-world lat/lon update, matching
    equation (8) in the paper - rotates the pixel displacement by the yaw
    angle (so it points in the correct real-world compass direction),
    converts to meters using the scale, then updates the position.

    yaw_deg: current heading in degrees (from IMU/magnetometer), 0 = North,
             90 = East (standard compass convention)
    """
    # CAMERA_MOUNTING_ROTATION_OFFSET_DEG corrects a fixed camera-mounting
    # rotation. Separately, FLIP_Y_AXIS corrects a coordinate-handedness
    # bug (image y-axis vs real-world north/south sense) - confirmed
    # necessary because a pure rotation offset alone did NOT generalize
    # across flights with different headings (84.9 worked for one flight's
    # heading, ~65 for another, neither fully correct) - but WITH the flip
    # applied, needed_offset values clustered tightly (231-262 degrees)
    # across many steps of a single flight, confirming this is the real fix.
    yaw_rad = math.radians(yaw_deg + CAMERA_MOUNTING_ROTATION_OFFSET_DEG)
    if FLIP_Y_AXIS:
        dy_px = -dy_px

    # Rotate pixel displacement into North/East meters, matching equation (8)
    d_east_m = scale * dx_px * math.cos(yaw_rad) - scale * dy_px * math.sin(yaw_rad)
    d_north_m = scale * dx_px * math.sin(yaw_rad) + scale * dy_px * math.cos(yaw_rad)

    d_lat, d_lon = meters_to_latlon_offset(d_east_m, d_north_m, current_lat)

    new_lat = current_lat + d_lat
    new_lon = current_lon + d_lon

    return new_lat, new_lon


# =============================================================
# Example usage / self-test
# =============================================================

if __name__ == "__main__":
    print("This module provides Visual Odometry functions - import and use")
    print("estimate_frame_displacement(), calculate_scale(), and")
    print("update_position() from your main flight loop.")
    print()
    print("Example flow per frame:")
    print("  1. displacement = estimate_frame_displacement(prev_frame, current_frame)")
    print("  2. terrain_elev = get_terrain_elevation_m(last_lat, last_lon, your_dem_function)")
    print("  3. scale = calculate_scale(barometric_altitude, terrain_elev)")
    print("  4. new_lat, new_lon = update_position(last_lat, last_lon,")
    print("       displacement['dx_px'], displacement['dy_px'], current_yaw, scale)")
