"""
Satellite Reference Map - Offline Preprocessing
=============================================================
Run this ONCE, before flight (not during). It processes your reference
map image and builds an index of distinctive features, each tagged with
its real GPS coordinate - this is what live camera frames get checked
against during flight for periodic position correction.

Uses AKAZE (not ORB) for the reference features, matching the paper's
choice - AKAZE is more robust to rotation differences between your live
camera frame and the reference map than ORB is.
"""

import cv2
import numpy as np
import pickle

REFERENCE_PATH = "reference.png"
OUTPUT_INDEX_PATH = "satellite_reference_index.pkl"
CONFIG_PATH = "reference_corners.txt"  # same corner-coordinate file used by trn_full.py

MAX_FEATURES = 8000  # keep at most this many features (the strongest, spread evenly over the map)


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
    """Loads saved reference corner GPS coords if available, or prompts for new ones -
    SAME logic/file as trn_full.py, so both stay consistent about which reference
    map (and which corners) are currently in use."""
    try:
        with open(CONFIG_PATH, "r") as f:
            lines = f.read().splitlines()
            saved = [float(x) for x in lines[:4]]
        print("\nFound saved reference corners (shared with trn_full.py):")
        print(f"  Top-left:     {saved[0]:.6f}, {saved[1]:.6f}")
        print(f"  Bottom-right: {saved[2]:.6f}, {saved[3]:.6f}")
        if input("Use these for building the satellite index? (y/n): ").strip().lower() == "y":
            return tuple(saved)
    except (FileNotFoundError, IndexError, ValueError):
        pass

    print("\nEnter the GPS coordinates of your CURRENT reference.png's corners.")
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


def limit_features(keypoints, descriptors, max_n, width, height, cells=40):
    """Keep at most max_n features: the strongest ones, but spread evenly over the map so no
    area is left empty (taking only the globally strongest would cluster them on high-contrast
    spots). Works by allowing the k strongest features per grid cell, raising k until there are
    enough, then trimming the weakest."""
    if len(keypoints) <= max_n:
        return keypoints, descriptors
    cell_w, cell_h = width / cells, height / cells
    by_cell = {}
    for i, kp in enumerate(keypoints):
        key = (int(kp.pt[0] // cell_w), int(kp.pt[1] // cell_h))
        by_cell.setdefault(key, []).append(i)
    for lst in by_cell.values():
        lst.sort(key=lambda i: -keypoints[i].response)
    k = 1
    while True:
        chosen = [i for lst in by_cell.values() for i in lst[:k]]
        if len(chosen) >= max_n or k > max(len(l) for l in by_cell.values()):
            break
        k += 1
    chosen.sort(key=lambda i: -keypoints[i].response)
    chosen = sorted(chosen[:max_n])
    return [keypoints[i] for i in chosen], descriptors[chosen]


def build_reference_index():
    top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon = get_reference_corners()

    print(f"\nLoading reference map: {REFERENCE_PATH}")
    reference_img = cv2.imread(REFERENCE_PATH, cv2.IMREAD_GRAYSCALE)
    if reference_img is None:
        raise FileNotFoundError(f"Could not load {REFERENCE_PATH}")

    ref_height, ref_width = reference_img.shape

    # Calculate the reference map's TRUE ground-sample-distance directly
    # from its known corner GPS coordinates (accurate, measured ground
    # distance) - NOT from an assumed capture altitude, which was causing
    # a serious bug (wildly wrong scale correction, live frames being
    # enlarged to 11000+ pixels wide, taking minutes per match).
    import math

    def haversine_distance_m(lat1, lon1, lat2, lon2):
        R = 6371000
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        d_phi = math.radians(lat2 - lat1)
        d_lambda = math.radians(lon2 - lon1)
        a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return R * c

    width_m = haversine_distance_m(top_left_lat, top_left_lon, top_left_lat, bottom_right_lon)
    height_m = haversine_distance_m(top_left_lat, top_left_lon, bottom_right_lat, top_left_lon)
    reference_gsd = ((width_m / ref_width) + (height_m / ref_height)) / 2

    gsd_x, gsd_y = width_m / ref_width, height_m / ref_height
    if abs(gsd_x - gsd_y) > 0.05 * max(gsd_x, gsd_y):
        raise SystemExit(
            f"STOP: these corners do not fit this image. The image is {ref_width} x {ref_height} px, "
            f"but the corners say {width_m:.0f} m wide / {height_m:.0f} m tall, i.e. "
            f"{gsd_x:.3f} m/px across and {gsd_y:.3f} m/px down. The two should be nearly equal. "
            f"Wrong corners, or reference_corners.txt belongs to a different map. "
            f"(delete reference_corners.txt and enter the right corners)")
    print(f"Reference true ground coverage: ~{width_m:.1f}m x {height_m:.1f}m")
    print(f"Reference true GSD: {reference_gsd:.4f} m/pixel (accurate, from corner GPS)")

    print("Extracting AKAZE features (this may take a moment for a large map)...")
    # AKAZE_THRESHOLD controls detector selectivity - higher = fewer, stronger
    # features kept. Default (0.001) gave 85,146 features on this map. Raising
    # it trades some coverage/robustness for speed (fewer features = faster
    # extraction AND faster matching downstream). Start around 0.004-0.006 to
    # roughly target ~10,000 features - adjust up/down after checking the
    # printed count below.
    AKAZE_THRESHOLD = 0.005
    fn = getattr(cv2, "AKAZE_create", None)
    if fn is None and hasattr(cv2, "xfeatures2d"):
        fn = getattr(cv2.xfeatures2d, "AKAZE_create", None)
    if fn is None:
        raise SystemExit("This OpenCV has no AKAZE (OpenCV 5.x moved it to contrib). Fix: "
                         "pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python ; "
                         "pip install 'opencv-contrib-python<5'")
    akaze = fn(threshold=AKAZE_THRESHOLD)
    # reference_mask.png (written by georeference_photo.py) marks the real photo area, so
    # the black corners made by rotating the photo north-up produce no false features.
    mask = cv2.imread("reference_mask.png", cv2.IMREAD_GRAYSCALE)
    if mask is not None and mask.shape != reference_img.shape:
        print("WARNING: reference_mask.png does not match reference.png - ignoring it")
        mask = None
    if mask is not None:
        print("Using reference_mask.png")
    keypoints, descriptors = akaze.detectAndCompute(reference_img, mask)
    print(f"Found {len(keypoints)} features")
    keypoints, descriptors = limit_features(keypoints, descriptors, MAX_FEATURES,
                                            ref_width, ref_height)
    print(f"Keeping {len(keypoints)} features (MAX_FEATURES = {MAX_FEATURES})")

    # Tag every keypoint with its real GPS coordinate, computed once here -
    # so during flight we never need to redo this math, just look it up.
    keypoint_gps = []
    keypoint_pixels = []
    for kp in keypoints:
        px, py = kp.pt
        lat, lon = pixel_to_gps(px, py, ref_width, ref_height,
                                 top_left_lat, top_left_lon, bottom_right_lat, bottom_right_lon)
        keypoint_gps.append((lat, lon))
        keypoint_pixels.append((px, py))

    index = {
        "descriptors": descriptors,
        "keypoint_gps": keypoint_gps,
        "keypoint_pixels": keypoint_pixels,
        "ref_width": ref_width,
        "ref_height": ref_height,
        "reference_gsd": reference_gsd,  # accurate, corner-GPS-based - fixes the
                                          # altitude-assumption bug in satellite_correction.py
    }

    with open(OUTPUT_INDEX_PATH, "wb") as f:
        pickle.dump(index, f)

    print(f"\nSaved reference index to {OUTPUT_INDEX_PATH}")
    print(f"({len(keypoints)} features, each tagged with a real GPS coordinate)")
    print(f"\nThis file is what your flight loop will load and check live frames against.")
    print(f"Re-run this script only if you change your reference map.")


if __name__ == "__main__":
    build_reference_index()
