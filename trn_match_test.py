"""
TRN (Terrain Reference Navigation) - Stage 1 Test Script
-----------------------------------------------------------
What this does:
  1. Loads two images: a big "reference map" and a small "query" photo
  2. Finds distinctive points (features) in each image
  3. Matches the points between the two images
  4. Draws lines connecting the matches, so you can SEE if it worked
  5. Estimates WHERE in the reference map the query image came from

This simulates: "drone takes a photo, does it match a location on our
pre-loaded map?" - without needing a drone, camera, or Pixhawk at all.
"""

import cv2          # OpenCV - the image processing library
import numpy as np  # Numpy - math library OpenCV relies on

# -------------------------------------------------------------
# STEP 1: Load the two images
# -------------------------------------------------------------
# Put reference.png and query.png in the SAME FOLDER as this script,
# or change these paths to point wherever you saved them.

reference_path = "reference.png"   # the big map
query_path = "query.png"           # the small "drone photo" cropped from it

# cv2.imread loads an image file into a format Python can work with
# cv2.IMREAD_GRAYSCALE converts it to black-and-white, which is standard
# for feature matching (color isn't needed and just adds complexity)
reference_img = cv2.imread(reference_path, cv2.IMREAD_GRAYSCALE)
query_img = cv2.imread(query_path, cv2.IMREAD_GRAYSCALE)

# Basic sanity check - if the files didn't load, stop here with a clear error
if reference_img is None:
    raise FileNotFoundError(f"Could not load {reference_path} - check the file is in this folder")
if query_img is None:
    raise FileNotFoundError(f"Could not load {query_path} - check the file is in this folder")

print(f"Reference image size: {reference_img.shape}")
print(f"Query image size: {query_img.shape}")

# -------------------------------------------------------------
# STEP 2: Find distinctive "feature points" in each image
# -------------------------------------------------------------
# ORB is an algorithm that scans an image and finds points that are
# easy to recognize again later - corners, sharp edges, unique textures.
# Think of it like finding "landmarks" in each photo.

orb = cv2.ORB_create(nfeatures=2000)  # nfeatures = how many landmarks to look for

# detectAndCompute does two things:
#   - keypoints: WHERE the landmarks are (pixel locations)
#   - descriptors: a numerical "fingerprint" describing what each landmark looks like
ref_keypoints, ref_descriptors = orb.detectAndCompute(reference_img, None)
query_keypoints, query_descriptors = orb.detectAndCompute(query_img, None)

print(f"Found {len(ref_keypoints)} landmarks in reference image")
print(f"Found {len(query_keypoints)} landmarks in query image")

# -------------------------------------------------------------
# STEP 3: Match the landmarks between the two images
# -------------------------------------------------------------
# BFMatcher = "Brute Force Matcher" - compares every fingerprint in the
# query image against every fingerprint in the reference image, and
# finds the closest matches (i.e. "this landmark looks like that one").

bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = bf.match(query_descriptors, ref_descriptors)

# Sort matches by quality (best/most confident matches first)
matches = sorted(matches, key=lambda m: m.distance)

print(f"Found {len(matches)} matches between the two images")

# -------------------------------------------------------------
# STEP 4: Visualize the matches (so you can SEE if it worked)
# -------------------------------------------------------------
# This draws both images side by side with lines connecting matched points.
# If TRN is "working," you should see lines connecting to the correct
# spot in the reference image, not scattered randomly everywhere.

num_matches_to_show = 30  # showing all of them gets cluttered/unreadable
match_visualization = cv2.drawMatches(
    query_img, query_keypoints,
    reference_img, ref_keypoints,
    matches[:num_matches_to_show],
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

cv2.imwrite("match_result.png", match_visualization)
print("Saved visualization to match_result.png - open this file to see the matches drawn out")

# -------------------------------------------------------------
# STEP 5: Estimate WHERE the query image is located in the reference
# -------------------------------------------------------------
# If we have enough good matches, we can calculate a "homography" -
# basically the math answer to "if I stretch/rotate/shift the query
# image this much, it lines up with this location in the reference image."
# From that, we can figure out the center point location.

MIN_MATCH_COUNT = 10  # need at least this many good matches to trust the result

if len(matches) >= MIN_MATCH_COUNT:
    # Pull out the actual pixel coordinates of the matched points
    query_pts = np.float32(
        [query_keypoints[m.queryIdx].pt for m in matches]
    ).reshape(-1, 1, 2)
    ref_pts = np.float32(
        [ref_keypoints[m.trainIdx].pt for m in matches]
    ).reshape(-1, 1, 2)

    # findHomography does the "if I transform the query, where does it
    # land in the reference" math. RANSAC filters out bad/wrong matches.
    homography_matrix, mask = cv2.findHomography(query_pts, ref_pts, cv2.RANSAC, 5.0)

    if homography_matrix is not None:
        h, w = query_img.shape
        # The four corners of the query image
        query_corners = np.float32(
            [[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]
        ).reshape(-1, 1, 2)

        # Transform those corners into reference-image coordinates
        transformed_corners = cv2.perspectiveTransform(query_corners, homography_matrix)

        # Center point = average of the 4 transformed corners
        center_x = np.mean(transformed_corners[:, 0, 0])
        center_y = np.mean(transformed_corners[:, 0, 1])

        print(f"\n>>> ESTIMATED LOCATION in reference image: x={center_x:.1f}, y={center_y:.1f}")
        print(">>> (this is a PIXEL location in reference.png - later, TRN would")
        print(">>> convert this to a real GPS coordinate using the map's known scale/corners)")
    else:
        print("\nCould not compute a reliable location - not enough consistent matches")
else:
    print(f"\nNot enough matches ({len(matches)}) to reliably estimate location - need at least {MIN_MATCH_COUNT}")
    print("Try a query image with more visible texture/features (roads, buildings, field edges)")
