"""
Visualize AKAZE Reference Points and Matching
=============================================================
Produces two output images:
  1. reference_keypoints_marked.png - your reference map with all AKAZE
     feature points marked as circles, showing what the offline
     preprocessing step actually found.
  2. akaze_match_visualization.png - a side-by-side view of a chosen test
     photo next to the reference map, with lines connecting each matched
     point - showing exactly how satellite correction identifies your
     drone's location.
"""

import cv2
import numpy as np

from satellite_correction import (
    load_reference_index, match_frame_to_reference,
    estimate_corrected_position, remove_measured_bias,
    calculate_gsd, CAMERA_HORIZONTAL_FOV_DEG,
)

REFERENCE_PATH = "reference.png"
TEST_PHOTO_PATH = "vo80_frame_020.jpg"   # change to whichever photo you want to visualize
TEST_PHOTO_ALTITUDE_M = 224.0           # altitude this photo was taken at
TEST_PHOTO_HEADING_DEG = 0.0            # heading this photo was taken at - needed
                                          # to compute the corrected GPS centroid

MAX_KEYPOINTS_TO_DRAW = 3000  # drawing all 10,000-85,000 points can make the
                                # image unreadably cluttered - draw a representative
                                # sample instead
MAX_MATCHES_TO_DRAW = 40        # keep the match visualization readable
MATCH_LINE_THICKNESS = 3        # bolder lines, easier to spot than cv2.drawMatches' default


def visualize_reference_keypoints():
    print("Loading reference index...")
    reference_index = load_reference_index()

    reference_img = cv2.imread(REFERENCE_PATH)
    if reference_img is None:
        raise FileNotFoundError(f"Could not load {REFERENCE_PATH}")

    keypoint_pixels = reference_index["keypoint_pixels"]
    print(f"Reference has {len(keypoint_pixels)} AKAZE feature points")

    if len(keypoint_pixels) > MAX_KEYPOINTS_TO_DRAW:
        indices = np.linspace(0, len(keypoint_pixels) - 1, MAX_KEYPOINTS_TO_DRAW, dtype=int)
        points_to_draw = [keypoint_pixels[i] for i in indices]
    else:
        points_to_draw = keypoint_pixels

    marked_img = reference_img.copy()
    for px, py in points_to_draw:
        cv2.circle(marked_img, (int(px), int(py)), radius=3, color=(0, 255, 0), thickness=1)

    output_path = "reference_keypoints_marked.png"
    cv2.imwrite(output_path, marked_img)
    print(f"Saved {output_path} ({len(points_to_draw)} points drawn, green circles)")


def draw_bold_matches(img_left, left_points, img_right, right_points):
    """
    Custom match visualization with THICK, easy-to-see lines - cv2.drawMatches
    only draws thin 1px lines with no thickness control, which get hard to
    follow visually with many matches.
    """
    h_left, w_left = img_left.shape[:2]
    h_right, w_right = img_right.shape[:2]
    canvas_height = max(h_left, h_right)
    canvas_width = w_left + w_right

    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    canvas[:h_left, :w_left] = img_left
    canvas[:h_right, w_left:w_left + w_right] = img_right

    rng = np.random.default_rng(42)  # fixed seed - consistent colors across runs

    for (lx, ly), (rx, ry) in zip(left_points, right_points):
        color = tuple(int(c) for c in rng.integers(80, 255, size=3))
        p1 = (int(lx), int(ly))
        p2 = (int(rx) + w_left, int(ry))
        cv2.line(canvas, p1, p2, color, thickness=MATCH_LINE_THICKNESS)
        cv2.circle(canvas, p1, radius=6, color=color, thickness=-1)
        cv2.circle(canvas, p2, radius=6, color=color, thickness=-1)

    return canvas


def visualize_matching():
    print(f"\nLoading test photo: {TEST_PHOTO_PATH}")
    test_frame_color = cv2.imread(TEST_PHOTO_PATH)
    test_frame_gray = cv2.imread(TEST_PHOTO_PATH, cv2.IMREAD_GRAYSCALE)
    if test_frame_gray is None:
        raise FileNotFoundError(f"Could not load {TEST_PHOTO_PATH}")

    reference_index = load_reference_index()
    reference_img_color = cv2.imread(REFERENCE_PATH)

    print("Matching against reference...")
    matches = match_frame_to_reference(test_frame_gray, reference_index, TEST_PHOTO_ALTITUDE_M)
    print(f"\n>>> TOTAL GOOD MATCHES FOUND: {len(matches)}")

    if len(matches) == 0:
        print("No matches found - nothing to visualize.")
        return

    # --- Compute and print the corrected GPS centroid ---
    frame_height, frame_width = test_frame_gray.shape
    current_gsd = calculate_gsd(TEST_PHOTO_ALTITUDE_M, CAMERA_HORIZONTAL_FOV_DEG, frame_width)
    correction = estimate_corrected_position(
        matches, frame_width, frame_height, current_gsd, TEST_PHOTO_HEADING_DEG
    )

    if correction is not None:
        bias_lat, bias_lon = remove_measured_bias(correction["lat"], correction["lon"])
        print(f">>> QUERY IMAGE CENTROID GPS (bias-corrected): {bias_lat:.6f}, {bias_lon:.6f}")
        print(f">>> Raw (before bias correction): {correction['lat']:.6f}, {correction['lon']:.6f}")
    else:
        print(">>> Not enough matches to compute a confident centroid GPS position.")

    # --- Draw the bold match visualization ---
    matches_to_draw = matches[:MAX_MATCHES_TO_DRAW]
    live_points = [m["live_pixel"] for m in matches_to_draw]
    ref_points = [m["ref_pixel"] for m in matches_to_draw]

    match_vis = draw_bold_matches(test_frame_color, live_points, reference_img_color, ref_points)

    output_path = "akaze_match_visualization.png"
    cv2.imwrite(output_path, match_vis)
    print(f"\nSaved {output_path} ({len(matches_to_draw)} of {len(matches)} matches shown, bold lines)")


if __name__ == "__main__":
    visualize_reference_keypoints()
    visualize_matching()
