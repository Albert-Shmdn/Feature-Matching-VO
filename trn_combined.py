"""
TRN (Terrain Reference Navigation) - Combined Script
-----------------------------------------------------------
Full pipeline in one go:
  query image + reference image  -->  matched pixel location  -->  real GPS coordinate

This is everything from trn_match_test.py and pixel_to_gps.py merged
together, so you get a GPS coordinate directly without manually typing
pixel values in between.
"""

import cv2
import numpy as np

# -------------------------------------------------------------
# CONFIG - edit these for your setup
# -------------------------------------------------------------

REFERENCE_PATH = "reference.png"
QUERY_PATH = "query.png"
CONFIG_PATH = "reference_corners.txt"  # stores the last-used corner coordinates

MIN_MATCH_COUNT = 10   # need at least this many good matches to trust the result
NUM_FEATURES = 2000    # how many ORB landmarks to look for per image


# -------------------------------------------------------------
# DMS (degrees/minutes/seconds) -> decimal degrees converter
# -------------------------------------------------------------
def dms_to_decimal(dms_string):
    """
    Converts a coordinate like 24°47'47.08"N into decimal degrees (24.796411).
    Also accepts plain decimal input like 24.796411 unchanged.
    """
    dms_string = dms_string.strip()

    # If it's already a plain decimal number (no degree symbol), just use it directly
    if "°" not in dms_string:
        return float(dms_string)

    direction = dms_string[-1].upper()  # last character: N, S, E, or W
    parts = dms_string[:-1].replace("°", " ").replace("'", " ").replace('"', " ").split()
    degrees = float(parts[0])
    minutes = float(parts[1]) if len(parts) > 1 else 0.0
    seconds = float(parts[2]) if len(parts) > 2 else 0.0

    decimal = degrees + minutes / 60 + seconds / 3600

    # South and West are negative in standard GPS decimal notation
    if direction in ("S", "W"):
        decimal = -decimal

    return decimal


# -------------------------------------------------------------
# Get corner coordinates - either reuse saved ones, or ask for new ones
# -------------------------------------------------------------
def get_reference_corners():
    use_existing = False

    try:
        with open(CONFIG_PATH, "r") as f:
            lines = f.read().splitlines()
            saved_top_left_lat = float(lines[0])
            saved_top_left_lon = float(lines[1])
            saved_bottom_right_lat = float(lines[2])
            saved_bottom_right_lon = float(lines[3])

        print(f"\nFound saved reference corners from a previous run:")
        print(f"  Top-left:     {saved_top_left_lat:.6f}, {saved_top_left_lon:.6f}")
        print(f"  Bottom-right: {saved_bottom_right_lat:.6f}, {saved_bottom_right_lon:.6f}")
        answer = input("Use these? (y = yes, n = enter new coordinates for a new reference image): ").strip().lower()
        if answer == "y":
            use_existing = True
    except (FileNotFoundError, IndexError, ValueError):
        pass  # no valid saved config yet, fall through to asking for new input

    if use_existing:
        return saved_top_left_lat, saved_top_left_lon, saved_bottom_right_lat, saved_bottom_right_lon

    # --- Ask for new corner coordinates ---
    print("\nEnter the GPS coordinates of your reference.png image's corners.")
    print('You can paste either format:')
    print('  Decimal:  24.796411')
    print('  DMS:      24°47\'47.08"N')
    print()

    top_left_lat = dms_to_decimal(input("Top-left latitude:      "))
    top_left_lon = dms_to_decimal(input("Top-left longitude:     "))
    bottom_right_lat = dms_to_decimal(input("Bottom-right latitude:  "))
    bottom_right_lon = dms_to_decimal(input("Bottom-right longitude: "))

    # Save these so next time you can just reuse them without re-typing
    with open(CONFIG_PATH, "w") as f:
        f.write(f"{top_left_lat}\n{top_left_lon}\n{bottom_right_lat}\n{bottom_right_lon}\n")

    return top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon


# -------------------------------------------------------------
# Pixel -> GPS conversion function (same as before)
# -------------------------------------------------------------
def pixel_to_gps(pixel_x, pixel_y, ref_width, ref_height,
                  top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon):
    fraction_x = pixel_x / ref_width
    fraction_y = pixel_y / ref_height
    lon = top_left_lon + fraction_x * (bottom_right_lon - top_left_lon)
    lat = top_left_lat + fraction_y * (bottom_right_lat - top_left_lat)
    return lat, lon


# -------------------------------------------------------------
# Main TRN matching + conversion pipeline
# -------------------------------------------------------------
def run_trn(reference_path, query_path, top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon):
    # --- Load images ---
    reference_img = cv2.imread(reference_path, cv2.IMREAD_GRAYSCALE)
    query_img = cv2.imread(query_path, cv2.IMREAD_GRAYSCALE)

    if reference_img is None:
        raise FileNotFoundError(f"Could not load {reference_path}")
    if query_img is None:
        raise FileNotFoundError(f"Could not load {query_path}")

    ref_height, ref_width = reference_img.shape

    # --- Find features ---
    orb = cv2.ORB_create(nfeatures=NUM_FEATURES)
    ref_kp, ref_desc = orb.detectAndCompute(reference_img, None)
    query_kp, query_desc = orb.detectAndCompute(query_img, None)

    print(f"Landmarks found - reference: {len(ref_kp)}, query: {len(query_kp)}")

    # --- Match features using Lowe's ratio test ---
    # For each point in the query image, find its TWO closest possible matches
    # in the reference image (not just the single best one).
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn_matches = bf.knnMatch(query_desc, ref_desc, k=2)

    # Keep a match only if the best candidate is CLEARLY better than the
    # second-best candidate - not just barely better. If they're close, it's
    # ambiguous (e.g. two similar-looking rooftops), so we throw it out rather
    # than guessing. This is the standard, more rigorous filtering approach
    # (Lowe's ratio test), stricter than crossCheck alone.
    RATIO_THRESHOLD = 0.75  # lower = stricter (fewer, higher-confidence matches)
    matches = []
    for match_pair in knn_matches:
        if len(match_pair) == 2:
            best, second_best = match_pair
            if best.distance < RATIO_THRESHOLD * second_best.distance:
                matches.append(best)

    matches = sorted(matches, key=lambda m: m.distance)

    print(f"Matches found (total, before filtering): {len(matches)}")

    # --- Keep only the strongest matches ---
    # BFMatcher with crossCheck finds mutual nearest-neighbor matches, but many
    # of these are still coincidental false matches, especially on repetitive
    # terrain (e.g. similar-looking rooftops). Using ALL of them for homography
    # drags down accuracy and makes the confidence score misleading (lots of
    # weak matches dilute the ratio even when the best matches are excellent).
    # Instead, keep only the best-scoring matches (lowest "distance" = most
    # confident) and discard the rest before doing any position calculation.
    GOOD_MATCH_COUNT = min(100, len(matches))
    good_matches = matches[:GOOD_MATCH_COUNT]
    print(f"Using top {len(good_matches)} strongest matches for position calculation")

    # --- Save visualization (of the filtered good matches) ---
    match_vis = cv2.drawMatches(
        query_img, query_kp, reference_img, ref_kp,
        good_matches[:30], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    cv2.imwrite("match_result.png", match_vis)

    # --- Check we have enough good matches to trust this ---
    if len(good_matches) < MIN_MATCH_COUNT:
        print(f"\nNOT ENOUGH GOOD MATCHES ({len(good_matches)}) - result unreliable, no GPS fix produced.")
        return None

    # --- Compute homography (maps query pixel positions -> reference pixel positions) ---
    # Now using only the filtered good_matches, not the full unfiltered list
    query_pts = np.float32([query_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    ref_pts = np.float32([ref_kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    homography, mask = cv2.findHomography(query_pts, ref_pts, cv2.RANSAC, 5.0)

    if homography is None:
        print("\nCould not compute a reliable match position - no GPS fix produced.")
        return None

    # --- Count how many matches RANSAC considered "good" (inliers) ---
    # This is a useful confidence signal: more inliers relative to total = more trustworthy match
    num_inliers = int(mask.sum())
    inlier_ratio = num_inliers / len(good_matches)
    print(f"RANSAC inliers: {num_inliers} / {len(good_matches)} good matches ({inlier_ratio:.0%})")

    # --- Find the center point of the query image, transformed into reference coordinates ---
    h, w = query_img.shape
    query_corners = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
    transformed_corners = cv2.perspectiveTransform(query_corners, homography)

    center_x = float(np.mean(transformed_corners[:, 0, 0]))
    center_y = float(np.mean(transformed_corners[:, 0, 1]))

    print(f"Matched pixel location in reference: x={center_x:.1f}, y={center_y:.1f}")

    # --- Convert to GPS ---
    lat, lon = pixel_to_gps(center_x, center_y, ref_width, ref_height,
                             top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon)

    print(f"\n>>> ESTIMATED GPS LOCATION: {lat:.6f}, {lon:.6f}")
    print(f">>> Confidence (inlier ratio): {inlier_ratio:.0%}")

    return {
        "lat": lat,
        "lon": lon,
        "pixel_x": center_x,
        "pixel_y": center_y,
        "num_matches": len(good_matches),
        "num_inliers": num_inliers,
        "inlier_ratio": inlier_ratio,
    }


if __name__ == "__main__":
    top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon = get_reference_corners()

    result = run_trn(REFERENCE_PATH, QUERY_PATH,
                      top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon)

    if result is None:
        print("\nNo confident GPS fix could be produced from this image pair.")
    else:
        print("\n--- Summary ---")
        print(f"GPS: {result['lat']:.6f}, {result['lon']:.6f}")
        print(f"Confidence: {result['inlier_ratio']:.0%} ({result['num_inliers']}/{result['num_matches']} inliers)")
