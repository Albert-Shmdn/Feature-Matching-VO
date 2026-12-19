"""
TRN (Terrain Reference Navigation) - Full AI Pipeline
=============================================================
GPS-denied localization prototype for a Pixhawk + companion computer drone.

Pipeline:
    query image (drone photo) + reference image (pre-loaded map)
        --> scale correction (using barometric altitude)
        --> SuperPoint feature extraction (AI)
        --> LightGlue feature matching (AI)
        --> homography + RANSAC confidence check
        --> pixel location --> real GPS coordinate

Run this file directly (Run button in VS Code, or `python trn_full.py`
in a terminal). It will prompt you for a few inputs each run.
"""

import math
import torch
import numpy as np
import cv2 

from lightglue import LightGlue, SuperPoint
from lightglue.utils import load_image, rbd


# =============================================================
# CONFIG - edit these for your setup
# =============================================================

REFERENCE_PATH = "reference.png"
QUERY_PATH = "query.png"
QUERY_SCALED_PATH = "query_scaled.png"      # auto-generated scale-corrected query
MATCH_VISUALIZATION_PATH = "match_result.png"
CONFIG_PATH = "reference_corners.txt"        # stores saved reference corner GPS coords

MIN_MATCH_COUNT = 10          # need at least this many good matches to trust a result
NUM_FEATURES = 2000           # max keypoints SuperPoint will look for per image

# --- Camera setup ---
# Horizontal field of view of your drone's camera, in degrees.
# CHECK YOUR CAMERA'S SPEC SHEET - this materially affects scale-correction
# accuracy. 78 is a placeholder/rough default only.
CAMERA_HORIZONTAL_FOV_DEG = 70.0

# Camera is assumed to be mounted pointing STRAIGHT DOWN (nadir, 90 degrees),
# gimbal-locked, no tilt. The GSD math below only holds true under this
# assumption - a tilted camera sees a non-uniform trapezoid of ground and
# would need a different (more complex) calculation.
CAMERA_ANGLE_DEG = 90.0

device = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================
# GPS coordinate helpers
# =============================================================

def dms_to_decimal(dms_string):
    """Converts '24°47'47.08"N' style input into decimal degrees (24.796411).
    Plain decimal input is passed through unchanged."""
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
    """Loads saved reference corner GPS coords if available, or prompts for new ones."""
    try:
        with open(CONFIG_PATH, "r") as f:
            lines = f.read().splitlines()
            saved = [float(x) for x in lines[:4]]
        print("\nFound saved reference corners from a previous run:")
        print(f"  Top-left:     {saved[0]:.6f}, {saved[1]:.6f}")
        print(f"  Bottom-right: {saved[2]:.6f}, {saved[3]:.6f}")
        if input("Use these? (y/n): ").strip().lower() == "y":
            return tuple(saved)
    except (FileNotFoundError, IndexError, ValueError):
        pass

    print("\nEnter the GPS coordinates of your reference image's corners.")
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
    """Converts a pixel location in the reference image into a real GPS coordinate,
    using simple linear interpolation between the known corner coordinates."""
    fraction_x = pixel_x / ref_width
    fraction_y = pixel_y / ref_height
    lon = top_left_lon + fraction_x * (bottom_right_lon - top_left_lon)
    lat = top_left_lat + fraction_y * (bottom_right_lat - top_left_lat)
    return lat, lon


# =============================================================
# Ground Sample Distance (GSD) + scale correction
# =============================================================

def haversine_distance_m(lat1, lon1, lat2, lon2):
    """Real-world ground distance in meters between two GPS coordinates."""
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def calculate_reference_gsd(top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon,
                             ref_width_px, ref_height_px):
    """Reference image GSD (meters/pixel), calculated from real measured ground
    distance using the known corner GPS coordinates. This is the ACCURATE method -
    it doesn't depend on guessing an equivalent altitude/zoom level."""
    width_m = haversine_distance_m(top_left_lat, top_left_lon, top_left_lat, bottom_right_lon)
    height_m = haversine_distance_m(top_left_lat, top_left_lon, bottom_right_lat, top_left_lon)

    gsd_x = width_m / ref_width_px
    gsd_y = height_m / ref_height_px
    avg_gsd = (gsd_x + gsd_y) / 2

    print(f"Reference ground coverage: ~{width_m:.1f}m x {height_m:.1f}m")
    print(f"Reference GSD: {avg_gsd:.3f} m/pixel")
    return avg_gsd


def calculate_query_gsd(altitude_m, horizontal_fov_deg, query_width_px):
    """Query image GSD (meters/pixel), calculated from the drone's current
    barometric altitude and the camera's known field of view. ASSUMES nadir
    (straight-down) pointing - see CAMERA_ANGLE_DEG note above."""
    fov_rad = math.radians(horizontal_fov_deg)
    ground_width_m = 2 * altitude_m * math.tan(fov_rad / 2)
    gsd = ground_width_m / query_width_px

    print(f"Query ground coverage at {altitude_m}m altitude: ~{ground_width_m:.1f}m wide")
    print(f"Query GSD: {gsd:.3f} m/pixel")
    return gsd


def scale_correct_query_image(query_path, output_path, query_gsd, reference_gsd):
    """Resizes the query image so its meters-per-pixel scale matches the
    reference image's scale, before matching. This is what corrects for the
    drone flying at a different altitude than the reference map represents."""
    scale_factor = query_gsd / reference_gsd
    print(f"Scale correction factor: {scale_factor:.3f}x "
          f"({'shrinking' if scale_factor < 1 else 'enlarging'} query image)")

    query_img = cv2.imread(query_path)
    h, w = query_img.shape[:2]
    new_w = max(1, int(w * scale_factor))
    new_h = max(1, int(h * scale_factor))

    resized = cv2.resize(query_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(output_path, resized)

    print(f"Query image resized from {w}x{h} to {new_w}x{new_h} -> saved as {output_path}")
    return output_path


# =============================================================
# AI matching pipeline (SuperPoint + LightGlue)
# =============================================================

def run_trn_matching(reference_path, query_path, extractor, matcher,
                      top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon):

    reference_tensor = load_image(reference_path).to(device)
    query_tensor = load_image(query_path).to(device)
    ref_height, ref_width = reference_tensor.shape[-2:]

    with torch.no_grad():
        ref_features = extractor.extract(reference_tensor)
        query_features = extractor.extract(query_tensor)

    print(f"\nLandmarks found - reference: {ref_features['keypoints'].shape[1]}, "
          f"query: {query_features['keypoints'].shape[1]}")

    with torch.no_grad():
        matches_output = matcher({"image0": query_features, "image1": ref_features})

    query_features_clean = rbd(query_features)
    ref_features_clean = rbd(ref_features)
    matches_clean = rbd(matches_output)

    matches = matches_clean["matches"]
    query_keypoints = query_features_clean["keypoints"]
    ref_keypoints = ref_features_clean["keypoints"]

    print(f"Matches found: {len(matches)}")

    if len(matches) < MIN_MATCH_COUNT:
        print(f"\nNOT ENOUGH MATCHES ({len(matches)}) - result unreliable, no GPS fix produced.")
        return None

    matched_query_pts = query_keypoints[matches[:, 0]].cpu().numpy()
    matched_ref_pts = ref_keypoints[matches[:, 1]].cpu().numpy()

    # --- Visualization ---
    reference_img_cv = cv2.imread(reference_path)
    query_img_cv = cv2.imread(query_path)
    cv_query_kp = [cv2.KeyPoint(float(x), float(y), 1) for x, y in matched_query_pts]
    cv_ref_kp = [cv2.KeyPoint(float(x), float(y), 1) for x, y in matched_ref_pts]
    cv_matches = [cv2.DMatch(i, i, 0) for i in range(len(matched_query_pts))]
    match_vis = cv2.drawMatches(
        query_img_cv, cv_query_kp, reference_img_cv, cv_ref_kp,
        cv_matches[:30], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    cv2.imwrite(MATCH_VISUALIZATION_PATH, match_vis)
    print(f"Saved visualization to {MATCH_VISUALIZATION_PATH}")

    # --- Homography + confidence ---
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


# =============================================================
# Main
# =============================================================

def main():
    print(f"Running on: {device}\n")

    top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon = get_reference_corners()

    ref_img_check = cv2.imread(REFERENCE_PATH)
    if ref_img_check is None:
        raise FileNotFoundError(f"Could not load {REFERENCE_PATH}")
    ref_height_px, ref_width_px = ref_img_check.shape[:2]

    query_img_check = cv2.imread(QUERY_PATH)
    if query_img_check is None:
        raise FileNotFoundError(f"Could not load {QUERY_PATH}")
    query_width_px = query_img_check.shape[1]

    print()
    reference_gsd = calculate_reference_gsd(
        top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon,
        ref_width_px, ref_height_px
    )

    print()
    barometric_altitude_m = float(input("Enter current barometric altitude (meters AGL): "))
    query_gsd = calculate_query_gsd(barometric_altitude_m, CAMERA_HORIZONTAL_FOV_DEG, query_width_px)

    print()
    scaled_query_path = scale_correct_query_image(QUERY_PATH, QUERY_SCALED_PATH, query_gsd, reference_gsd)

    print("\nLoading SuperPoint (feature extractor) and LightGlue (matcher) models...")
    extractor = SuperPoint(max_num_keypoints=NUM_FEATURES).eval().to(device)
    matcher = LightGlue(features="superpoint").eval().to(device)
    print("Models loaded.")

    result = run_trn_matching(
        REFERENCE_PATH, scaled_query_path, extractor, matcher,
        top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon
    )

    if result is None:
        print("\nNo confident GPS fix could be produced from this image pair.")
    else:
        print("\n--- Summary ---")
        print(f"GPS: {result['lat']:.6f}, {result['lon']:.6f}")
        print(f"Confidence: {result['inlier_ratio']:.0%} ({result['num_inliers']}/{result['num_matches']} inliers)")


if __name__ == "__main__":
    main()
