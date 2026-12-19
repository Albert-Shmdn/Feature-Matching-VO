"""
Satellite Correction - Periodic Position Correction
=============================================================
Run periodically during flight (e.g. every few seconds - NOT every frame,
this is heavier than VO). Checks the current camera frame against the
preprocessed reference index (built once by build_reference_index.py).

If good matches are found, computes a corrected GPS position and nudges
the VO-accumulated position back toward it - this is what keeps VO's
drift from growing unbounded over a long flight.

APPROACH (following the paper): rather than computing a full-frame
homography (expensive, and fragile when only part of the frame overlaps
known reference features), this uses each individual matched keypoint's
KNOWN GPS location directly - if a feature in the live frame matches a
reference feature at a known GPS position, and we know that feature's
pixel offset from the frame center, we can directly back out where the
CAMERA CENTER must be. Averaging this across several matches gives a
robust corrected position estimate.
"""

import cv2
import numpy as np
import pickle
import math


REFERENCE_INDEX_PATH = "satellite_reference_index.pkl"

MIN_GOOD_MATCHES = 6         # need at least this many to trust a correction
MATCH_RATIO_THRESHOLD = 0.75  # Lowe's ratio test threshold

# Camera setup - same as used elsewhere in this project (DJI Air 2S)
CAMERA_HORIZONTAL_FOV_DEG = 77.3

# This reference map's imagery represents ground detail as if captured
# from this altitude - used to scale-correct live frames before matching,
# same fix that was needed for the earlier TRN matching experiments.
REFERENCE_EQUIVALENT_ALTITUDE_M = 500.0


def calculate_gsd(altitude_m, horizontal_fov_deg, image_width_px):
    """Ground Sample Distance (meters/pixel) for a nadir photo."""
    fov_rad = math.radians(horizontal_fov_deg)
    ground_width_m = 2 * altitude_m * math.tan(fov_rad / 2)
    return ground_width_m / image_width_px


def scale_correct_live_frame(live_frame_gray, current_altitude_m, reference_gsd):
    """
    Resizes the live frame so its ground-sample-distance matches the
    reference map's TRUE scale (calculated accurately from corner GPS
    coordinates in build_reference_index.py, stored in the index), before
    matching. Previously this used an ALTITUDE ASSUMPTION for the
    reference's scale, which was badly wrong for this reference map and
    caused live frames to be enlarged to 11000+ pixels wide - fixed now
    by using the real, measured reference_gsd instead of guessing.
    """
    live_width_px = live_frame_gray.shape[1]

    live_gsd = calculate_gsd(current_altitude_m, CAMERA_HORIZONTAL_FOV_DEG, live_width_px)

    scale_factor = live_gsd / reference_gsd
    print(f"  [debug] live_width_px={live_width_px}, live_gsd={live_gsd:.4f} m/px, "
          f"reference_gsd={reference_gsd:.4f} m/px, scale_factor={scale_factor:.4f}")

    h, w = live_frame_gray.shape[:2]
    new_w = max(1, int(w * scale_factor))
    new_h = max(1, int(h * scale_factor))

    resized = cv2.resize(live_frame_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized


def load_reference_index(path=REFERENCE_INDEX_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def match_frame_to_reference(live_frame_gray, reference_index, current_altitude_m):
    """
    Extracts AKAZE features from the live frame and matches them against
    the preprocessed reference index. Returns the list of good matches
    (live frame keypoint <-> reference GPS location pairs), or an empty
    list if nothing reliable was found.

    current_altitude_m: the drone's current barometric altitude - used to
    scale-correct the live frame to match the reference map's scale
    before matching (see scale_correct_live_frame).
    """
    import time
    t0 = time.time()

    original_width = live_frame_gray.shape[1]
    reference_gsd = reference_index["reference_gsd"]

    scale_corrected_frame = scale_correct_live_frame(
        live_frame_gray, current_altitude_m, reference_gsd
    )
    t1 = time.time()
    print(f"  [timing] scale correction: {t1 - t0:.2f}s "
          f"(live frame resized to {scale_corrected_frame.shape[1]}x{scale_corrected_frame.shape[0]})")

    scale_used = scale_corrected_frame.shape[1] / original_width

    akaze = cv2.AKAZE_create()
    live_keypoints, live_descriptors = akaze.detectAndCompute(scale_corrected_frame, None)
    t2 = time.time()
    print(f"  [timing] AKAZE extraction on live frame: {t2 - t1:.2f}s ({len(live_keypoints)} keypoints)")

    if live_descriptors is None or len(live_keypoints) == 0:
        return []

    ref_descriptors = reference_index["descriptors"]

    # FLANN with LSH indexing - MUCH faster than brute-force (BFMatcher) when
    # matching against a large reference set (tens of thousands of features).
    # Brute-force compares every live feature against every single reference
    # feature (millions of comparisons); FLANN builds a proper search index
    # instead, which is what actually makes this run in seconds rather than
    # many minutes.
    FLANN_INDEX_LSH = 6
    index_params = dict(algorithm=FLANN_INDEX_LSH, table_number=6, key_size=12, multi_probe_level=1)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    knn_matches = flann.knnMatch(live_descriptors, ref_descriptors, k=2)
    t3 = time.time()
    print(f"  [timing] FLANN matching: {t3 - t2:.2f}s")

    good_matches = []
    for match_pair in knn_matches:
        if len(match_pair) == 2:
            best, second_best = match_pair
            if best.distance < MATCH_RATIO_THRESHOLD * second_best.distance:
                # Map the matched pixel location back to ORIGINAL (pre-resize)
                # frame coordinates, since that's the scale the caller expects
                resized_px, resized_py = live_keypoints[best.queryIdx].pt
                original_px = resized_px / scale_used
                original_py = resized_py / scale_used
                good_matches.append({
                    "live_pixel": (original_px, original_py),
                    "ref_gps": reference_index["keypoint_gps"][best.trainIdx],
                    "ref_pixel": reference_index["keypoint_pixels"][best.trainIdx],
                })

    return good_matches


def estimate_corrected_position(good_matches, frame_width, frame_height,
                                 current_gsd_m_per_px, current_heading_deg):
    """
    Given a set of matched keypoints (each with a known real GPS location
    and a pixel position in the live frame), estimates the camera's true
    center position - following the paper's approach of using per-keypoint
    offset from center rather than a full-frame homography.

    FIXED: now applies the SAME camera-mounting rotation offset and axis
    flip that visual_odometry.py's update_position() uses - previously
    this used raw heading only, silently carrying the same uncorrected
    camera-mounting error VO had before it was fixed. This caused a
    heading-dependent bias that "recalibrating a constant offset" could
    never fully correct, since the true error varies with heading.
    """
    from visual_odometry import CAMERA_MOUNTING_ROTATION_OFFSET_DEG, FLIP_Y_AXIS

    if len(good_matches) < MIN_GOOD_MATCHES:
        return None

    frame_center_x = frame_width / 2
    frame_center_y = frame_height / 2
    heading_rad = math.radians(current_heading_deg + CAMERA_MOUNTING_ROTATION_OFFSET_DEG)

    candidate_lats = []
    candidate_lons = []

    for match in good_matches:
        px, py = match["live_pixel"]
        ref_lat, ref_lon = match["ref_gps"]

        offset_x_px = px - frame_center_x
        offset_y_px = py - frame_center_y
        if FLIP_Y_AXIS:
            offset_y_px = -offset_y_px

        offset_x_m = offset_x_px * current_gsd_m_per_px
        offset_y_m = offset_y_px * current_gsd_m_per_px

        offset_east_m = offset_x_m * math.cos(heading_rad) - offset_y_m * math.sin(heading_rad)
        offset_north_m = offset_x_m * math.sin(heading_rad) + offset_y_m * math.cos(heading_rad)

        meters_per_deg_lat = 111320.0
        meters_per_deg_lon = 111320.0 * math.cos(math.radians(ref_lat))
        offset_lat = offset_north_m / meters_per_deg_lat
        offset_lon = offset_east_m / meters_per_deg_lon

        candidate_lats.append(ref_lat - offset_lat)
        candidate_lons.append(ref_lon - offset_lon)

    corrected_lat = float(np.mean(candidate_lats))
    corrected_lon = float(np.mean(candidate_lons))

    lat_std = float(np.std(candidate_lats))
    lon_std = float(np.std(candidate_lons))

    return {
        "lat": corrected_lat,
        "lon": corrected_lon,
        "num_matches": len(good_matches),
        "agreement_std_deg": max(lat_std, lon_std),
    }


def apply_correction(vo_lat, vo_lon, correction_result, blend_weight=0.5):
    """
    Blends the VO-accumulated position with the satellite correction,
    rather than fully replacing it - a smoother, more robust update than
    an abrupt jump. blend_weight=0.5 means "trust VO and satellite
    correction equally"; raise it toward 1.0 to trust the satellite
    correction more.
    """
    new_lat = vo_lat + blend_weight * (correction_result["lat"] - vo_lat)
    new_lon = vo_lon + blend_weight * (correction_result["lon"] - vo_lon)
    return new_lat, new_lon


# --- Empirically-measured systematic bias correction ---
# Determined from 5 real test photos flown over the reference map's actual
# coverage area, comparing satellite-correction output against real GPS.
# The correction was consistently biased ~103m toward the southeast across
# all 5 photos (std dev only ~18m/9m) - almost certainly from a small
# imprecision in the reference map's corner GPS coordinates, which shifts
# every pixel-to-GPS conversion by the same fixed amount. Rather than
# re-measuring corners (error-prone), we subtract this measured average
# bias directly from every future correction.
MEASURED_BIAS_LAT_DEG = 0.0   # RESET - the previous bias was masking the real bug
                                # (missing rotation/flip correction, now fixed above).
                                # Re-measure a small residual bias AFTER confirming
                                # the rotation fix alone improves accuracy.
MEASURED_BIAS_LON_DEG = 0.0


def remove_measured_bias(lat, lon):
    """Subtracts the empirically-measured systematic bias from a raw
    satellite-correction position, to get a more accurate final estimate."""
    corrected_lat = lat - MEASURED_BIAS_LAT_DEG
    corrected_lon = lon - MEASURED_BIAS_LON_DEG
    return corrected_lat, corrected_lon


if __name__ == "__main__":
    print("This module provides satellite correction functions - import and use")
    print("during your flight loop, periodically (e.g. every few seconds), not")
    print("every frame.")
    print()
    print("Example usage:")
    print("  reference_index = load_reference_index()")
    print("  matches = match_frame_to_reference(current_frame_gray, reference_index, current_altitude_m)")
    print("  correction = estimate_corrected_position(matches, frame_w, frame_h, gsd, heading)")
    print("  if correction is not None:")
    print("      vo_lat, vo_lon = apply_correction(vo_lat, vo_lon, correction)")
