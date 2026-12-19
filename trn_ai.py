"""
TRN (Terrain Reference Navigation) - AI-Based Matching
-----------------------------------------------------------
Same overall goal as the classical version (trn_combined.py), but uses
neural networks instead of hand-coded rules:

  SuperPoint  = a neural network that finds distinctive feature points
                (replaces ORB)
  LightGlue   = a neural network that matches those points between two
                images (replaces Lowe's ratio test / BFMatcher)

These were TRAINED on huge datasets to learn what makes a good feature
and a good match, rather than following a fixed formula a human wrote.
This generally makes them far more robust to real-world differences in
lighting, angle, and season between your live photo and reference map.
"""

import torch
import numpy as np
import cv2

from lightglue import LightGlue, SuperPoint
from lightglue.utils import load_image, rbd

# -------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------
REFERENCE_PATH = "reference.png"
QUERY_PATH = "query.png"
QUERY_SCALED_PATH = "query_scaled.png"  # auto-generated, scale-corrected version of query.png
CONFIG_PATH = "reference_corners.txt"

MIN_MATCH_COUNT = 10

# --- Camera field of view ---
# This is the HORIZONTAL field of view of your drone's camera, in degrees.
# Check your camera's spec sheet for this - it's needed to calculate how
# much real-world ground a photo covers at a given altitude.
# 78 is a common rough default for many small drone cameras - REPLACE this
# with your actual camera's real horizontal FOV for accurate results.
CAMERA_HORIZONTAL_FOV_DEG = 78.0

# --- Camera mounting angle ---
# Hardcoded to 90 degrees = pointing STRAIGHT DOWN (nadir), gimbal-locked,
# no tilt. This matches your setup exactly, and is what the GSD formula
# below assumes - the math becomes simple/accurate specifically BECAUSE
# there's no tilt to account for. If you ever mount the camera at any
# other angle, this whole GSD calculation would need to change (a tilted
# camera sees a trapezoid of ground, not a simple square, and GSD becomes
# non-uniform across the frame) - so this constant is a hard assumption
# baked into the rest of the script, not just a label.
CAMERA_ANGLE_DEG = 90.0  # 90 = straight down (nadir). Do not change unless
                          # the physical camera mount actually changes.

# --- Reference map "equivalent altitude" ---
# Hardcoded assumption: treat the reference map as if it were a photo taken
# from this altitude, using the SAME camera FOV as the drone. This is a
# simplification - a Google Maps/Earth screenshot isn't really "a photo from
# 300m," it's a rendered map at whatever zoom you picked. The GPS-corner-based
# calculation (calculate_reference_gsd) is more physically accurate, since it
# uses real measured ground distance rather than assuming an equivalent
# altitude - but this hardcoded approach is simpler or convenient for the map
# UI, and pixel dimensions were rendered specifically to correspond to this
# altitude assumption.
REFERENCE_ALTITUDE_M = 300.0

# Use GPU if available (won't be, on your laptop/Nano CPU-only setup),
# otherwise falls back to CPU automatically - just slower.
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on: {device}")


# -------------------------------------------------------------
# Ground Sample Distance (GSD) + scale correction
# -------------------------------------------------------------
import math

def haversine_distance_m(lat1, lon1, lat2, lon2):
    """
    Calculates real-world ground distance (in meters) between two GPS
    coordinates. Needed to figure out how many real meters your reference
    image actually covers, from its corner coordinates.
    """
    R = 6371000  # Earth's radius in meters
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (math.sin(d_phi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def calculate_reference_gsd(top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon,
                             ref_width_px, ref_height_px):
    """
    Calculates the reference image's Ground Sample Distance (GSD) - how
    many real-world meters each pixel represents. Uses the known corner
    GPS coordinates and the image's pixel dimensions.
    """
    # Width: distance from top-left to top-right (same latitude as top-left,
    # longitude of bottom-right - approximated using top-left lat for simplicity,
    # fine for the small areas we're working with)
    width_m = haversine_distance_m(top_left_lat, top_left_lon, top_left_lat, bottom_right_lon)
    height_m = haversine_distance_m(top_left_lat, top_left_lon, bottom_right_lat, top_left_lon)

    gsd_x = width_m / ref_width_px   # meters per pixel, horizontally
    gsd_y = height_m / ref_height_px  # meters per pixel, vertically

    # Average the two - they should be close if the screenshot wasn't stretched
    avg_gsd = (gsd_x + gsd_y) / 2

    print(f"Reference ground coverage: ~{width_m:.1f}m x {height_m:.1f}m")
    print(f"Reference GSD: {avg_gsd:.3f} m/pixel")

    return avg_gsd


def calculate_query_gsd(altitude_m, horizontal_fov_deg, query_width_px):
    """
    Calculates the query (live drone photo) image's GSD, based on the
    drone's current barometric altitude, the camera's known field of view,
    and the photo's pixel width.

    ASSUMES the camera is pointing straight down (nadir, 90 degrees) with
    no tilt - this is what makes "altitude" directly usable as the distance
    to the ground across the WHOLE frame. If the camera were tilted, the
    ground distance would vary across the image (closer at the bottom of
    frame, farther at the top) and this simple formula would no longer be
    accurate.
    """
    fov_rad = math.radians(horizontal_fov_deg)
    ground_width_m = 2 * altitude_m * math.tan(fov_rad / 2)
    gsd = ground_width_m / query_width_px

    print(f"Query ground coverage at {altitude_m}m altitude: ~{ground_width_m:.1f}m wide")
    print(f"Query GSD: {gsd:.3f} m/pixel")

    return gsd


def scale_correct_query_image(query_path, output_path, query_gsd, reference_gsd):
    """
    Resizes the query image so its GSD matches the reference image's GSD -
    i.e. makes both images represent a similar number of real-world meters
    per pixel, before feeding them into the matching algorithm. This is
    what actually corrects for the drone flying at a different altitude
    than the reference map was captured/zoomed at.
    """
    scale_factor = query_gsd / reference_gsd
    print(f"Scale correction factor: {scale_factor:.3f}x "
          f"({'shrinking' if scale_factor < 1 else 'enlarging'} query image)")

    query_img = cv2.imread(query_path)
    h, w = query_img.shape[:2]
    new_w = max(1, int(w * scale_factor))
    new_h = max(1, int(h * scale_factor))

    resized = cv2.resize(query_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(output_path, resized)

    print(f"Query image resized from {w}x{h} to {new_w}x{new_h}, saved as {output_path}")
    return output_path


# -------------------------------------------------------------
# DMS -> decimal + saved corner reuse (same as before)
# -------------------------------------------------------------
def dms_to_decimal(dms_string):
    dms_string = dms_string.strip()
    if "°" not in dms_string:
        return float(dms_string)
    direction = dms_string[-1].upper()
    parts = dms_string[:-1].replace("°", " ").replace("'", " ").replace('"', " ").split()
    degrees = float(parts[0])
    minutes = float(parts[1]) if len(parts) > 1 else 0.0
    seconds = float(parts[2]) if len(parts) > 2 else 0.0
    decimal = degrees + minutes / 60 + seconds / 3600
    if direction in ("S", "W"):
        decimal = -decimal
    return decimal


def get_reference_corners():
    use_existing = False
    try:
        with open(CONFIG_PATH, "r") as f:
            lines = f.read().splitlines()
            saved = [float(x) for x in lines[:4]]
        print(f"\nFound saved reference corners from a previous run:")
        print(f"  Top-left:     {saved[0]:.6f}, {saved[1]:.6f}")
        print(f"  Bottom-right: {saved[2]:.6f}, {saved[3]:.6f}")
        answer = input("Use these? (y/n): ").strip().lower()
        if answer == "y":
            use_existing = True
    except (FileNotFoundError, IndexError, ValueError):
        pass

    if use_existing:
        return tuple(saved)

    print("\nEnter the GPS coordinates of your reference.png image's corners.")
    print('Decimal (24.796411) or DMS (24°47\'47.08"N) both work.\n')
    top_left_lat = dms_to_decimal(input("Top-left latitude:      "))
    top_left_lon = dms_to_decimal(input("Top-left longitude:     "))
    bottom_right_lat = dms_to_decimal(input("Bottom-right latitude:  "))
    bottom_right_lon = dms_to_decimal(input("Bottom-right longitude: "))

    with open(CONFIG_PATH, "w") as f:
        f.write(f"{top_left_lat}\n{top_left_lon}\n{bottom_right_lat}\n{bottom_right_lon}\n")

    return top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon


def pixel_to_gps(pixel_x, pixel_y, ref_width, ref_height,
                  top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon):
    fraction_x = pixel_x / ref_width
    fraction_y = pixel_y / ref_height
    lon = top_left_lon + fraction_x * (bottom_right_lon - top_left_lon)
    lat = top_left_lat + fraction_y * (bottom_right_lat - top_left_lat)
    return lat, lon


# -------------------------------------------------------------
# Load the AI models (this happens once, takes a few seconds)
# -------------------------------------------------------------
print("Loading SuperPoint (feature extractor) and LightGlue (matcher) models...")
extractor = SuperPoint(max_num_keypoints=2000).eval().to(device)
matcher = LightGlue(features="superpoint").eval().to(device)
print("Models loaded.\n")


# -------------------------------------------------------------
# Main AI-based TRN pipeline
# -------------------------------------------------------------
def run_trn_ai(reference_path, query_path,
               top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon):

    # load_image reads the image and converts it into the tensor format
    # (numeric format) these neural networks expect as input
    reference_tensor = load_image(reference_path).to(device)
    query_tensor = load_image(query_path).to(device)

    ref_height, ref_width = reference_tensor.shape[-2:]

    # --- Extract features using SuperPoint ---
    # Instead of a fixed rule (like ORB's corner-detection formula), the
    # network itself decides what points are distinctive/useful, based on
    # what it learned from training data.
    with torch.no_grad():
        ref_features = extractor.extract(reference_tensor)
        query_features = extractor.extract(query_tensor)

    print(f"Landmarks found - reference: {ref_features['keypoints'].shape[1]}, "
          f"query: {query_features['keypoints'].shape[1]}")

    # --- Match using LightGlue ---
    # This network takes both sets of features and directly outputs which
    # points correspond to each other, learned end-to-end rather than via
    # a hand-coded distance-ratio rule.
    with torch.no_grad():
        matches_output = matcher({"image0": query_features, "image1": ref_features})

    # Strip the batch dimension (rbd = "remove batch dimension", a LightGlue helper)
    query_features_clean = rbd(query_features)
    ref_features_clean = rbd(ref_features)
    matches_clean = rbd(matches_output)

    matches = matches_clean["matches"]  # indices of matched keypoint pairs
    query_keypoints = query_features_clean["keypoints"]
    ref_keypoints = ref_features_clean["keypoints"]

    print(f"Matches found: {len(matches)}")

    if len(matches) < MIN_MATCH_COUNT:
        print(f"\nNOT ENOUGH MATCHES ({len(matches)}) - result unreliable, no GPS fix produced.")
        return None

    # Pull out the actual pixel coordinates of matched points
    matched_query_pts = query_keypoints[matches[:, 0]].cpu().numpy()
    matched_ref_pts = ref_keypoints[matches[:, 1]].cpu().numpy()

    # --- Save a visualization ---
    reference_img_cv = cv2.imread(reference_path)
    query_img_cv = cv2.imread(query_path)

    # Build cv2 KeyPoint objects and DMatch objects so we can reuse cv2's
    # drawMatches function for visualization, same as the classical version
    cv_query_kp = [cv2.KeyPoint(float(x), float(y), 1) for x, y in matched_query_pts]
    cv_ref_kp = [cv2.KeyPoint(float(x), float(y), 1) for x, y in matched_ref_pts]
    cv_matches = [cv2.DMatch(i, i, 0) for i in range(len(matched_query_pts))]

    match_vis = cv2.drawMatches(
        query_img_cv, cv_query_kp, reference_img_cv, cv_ref_kp,
        cv_matches[:30], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    cv2.imwrite("match_result_ai.png", match_vis)
    print("Saved visualization to match_result_ai.png")

    # --- Compute homography + confidence, same approach as before ---
    homography, mask = cv2.findHomography(
        matched_query_pts.reshape(-1, 1, 2),
        matched_ref_pts.reshape(-1, 1, 2),
        cv2.RANSAC, 5.0
    )

    if homography is None:
        print("\nCould not compute a reliable match position - no GPS fix produced.")
        return None

    num_inliers = int(mask.sum())
    inlier_ratio = num_inliers / len(matches)
    print(f"RANSAC inliers: {num_inliers} / {len(matches)} ({inlier_ratio:.0%})")

    h, w = query_img_cv.shape[:2]
    query_corners = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
    transformed_corners = cv2.perspectiveTransform(query_corners, homography)

    center_x = float(np.mean(transformed_corners[:, 0, 0]))
    center_y = float(np.mean(transformed_corners[:, 0, 1]))

    print(f"Matched pixel location in reference: x={center_x:.1f}, y={center_y:.1f}")

    lat, lon = pixel_to_gps(center_x, center_y, ref_width, ref_height,
                             top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon)

    print(f"\n>>> ESTIMATED GPS LOCATION: {lat:.6f}, {lon:.6f}")
    print(f">>> Confidence (inlier ratio): {inlier_ratio:.0%}")

    return {
        "lat": lat, "lon": lon,
        "pixel_x": center_x, "pixel_y": center_y,
        "num_matches": len(matches),
        "num_inliers": num_inliers,
        "inlier_ratio": inlier_ratio,
    }


if __name__ == "__main__":
    top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon = get_reference_corners()

    # --- Get the reference image's pixel dimensions ---
    ref_img_check = cv2.imread(REFERENCE_PATH)
    if ref_img_check is None:
        raise FileNotFoundError(f"Could not load {REFERENCE_PATH}")
    ref_height_px, ref_width_px = ref_img_check.shape[:2]

    # --- Calculate reference GSD using the hardcoded 300m equivalent altitude ---
    # (Uses the same altitude/FOV formula as the query image, rather than the
    # more precise GPS-corner-distance method, per the hardcoded assumption above.)
    reference_gsd = calculate_query_gsd(REFERENCE_ALTITUDE_M, CAMERA_HORIZONTAL_FOV_DEG, ref_width_px)

    # --- Ask for this scan's barometric altitude ---
    print()
    barometric_altitude_m = float(input("Enter current barometric altitude (meters AGL): "))

    # --- Get the query image's pixel width ---
    query_img_check = cv2.imread(QUERY_PATH)
    if query_img_check is None:
        raise FileNotFoundError(f"Could not load {QUERY_PATH}")
    query_width_px = query_img_check.shape[1]

    # --- Calculate query GSD from altitude + camera FOV ---
    query_gsd = calculate_query_gsd(barometric_altitude_m, CAMERA_HORIZONTAL_FOV_DEG, query_width_px)

    # --- Resize query image so its scale matches the reference ---
    scale_corrected_query_path = scale_correct_query_image(
        QUERY_PATH, QUERY_SCALED_PATH, query_gsd, reference_gsd
    )
    print()

    result = run_trn_ai(REFERENCE_PATH, scale_corrected_query_path,
                         top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon)

    if result is None:
        print("\nNo confident GPS fix could be produced from this image pair.")
    else:
        print("\n--- Summary ---")
        print(f"GPS: {result['lat']:.6f}, {result['lon']:.6f}")
        print(f"Confidence: {result['inlier_ratio']:.0%} ({result['num_inliers']}/{result['num_matches']} inliers)")
