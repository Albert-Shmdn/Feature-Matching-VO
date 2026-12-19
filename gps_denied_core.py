"""
gps_denied_core.py
=============================================================
Consolidated core library for the whole GPS-denied navigation project:
telemetry/frame extraction, Visual Odometry, satellite (AKAZE) correction,
and calibration routines - all in one place.

Import this from pipeline.py. You shouldn't need to edit this file often -
per-flight settings belong in pipeline.py's CONFIG section instead.
"""

import cv2
import numpy as np
import csv
import math
import pickle
import statistics

# =============================================================
# CALIBRATED CONSTANTS - update only when hardware/mounting changes
# =============================================================
# --- Arducam AR0234 + M12 3.6 mm lens, 1920x1200, mounted backward on the gimbal ---
# Measured from the 200 m calibration flight (calibrate_new_camera.py) on lens-corrected
# frames in RAW sensor orientation. camera_orientation.ROTATE_180 (turn frames 180 deg
# after capture) is added below automatically - do not add it by hand.
CAMERA_HORIZONTAL_FOV_DEG = 80.4     # from lens calibration; replaced at run time by camera_calibration.npz
SCALE_CORRECTION_FACTOR = 0.00083
CAMERA_MOUNTING_ROTATION_OFFSET_DEG_RAW = -51.0
FLIP_Y_AXIS = True                   # unconfirmed by a sideways leg - see calibrate_new_camera.py note

try:
    import camera_orientation as _orientation
    _rotated = bool(_orientation.ROTATE_180)
except ImportError:                  # old setups without camera_orientation.py
    _rotated = False
CAMERA_MOUNTING_ROTATION_OFFSET_DEG = (
    (CAMERA_MOUNTING_ROTATION_OFFSET_DEG_RAW + (180.0 if _rotated else 0.0) + 180.0) % 360.0 - 180.0)

# --- DJI Air 2S footage (only for the replay benchmarks) ---
AIR2S_HORIZONTAL_FOV_DEG = 77.3
AIR2S_SCALE_CORRECTION_FACTOR = 0.000891
AIR2S_ROTATION_OFFSET_DEG = -10.1
AIR2S_FLIP_Y_AXIS = True


def use_air2s_constants():
    """Switch the constants above to the Air 2S replay footage's values."""
    global CAMERA_HORIZONTAL_FOV_DEG, SCALE_CORRECTION_FACTOR
    global CAMERA_MOUNTING_ROTATION_OFFSET_DEG, FLIP_Y_AXIS
    CAMERA_HORIZONTAL_FOV_DEG = AIR2S_HORIZONTAL_FOV_DEG
    SCALE_CORRECTION_FACTOR = AIR2S_SCALE_CORRECTION_FACTOR
    CAMERA_MOUNTING_ROTATION_OFFSET_DEG = AIR2S_ROTATION_OFFSET_DEG
    FLIP_Y_AXIS = AIR2S_FLIP_Y_AXIS


MEASURED_BIAS_LAT_DEG = 0.0          # residual per-reference-map bias - see calibrate_bias()
MEASURED_BIAS_LON_DEG = 0.0

AKAZE_THRESHOLD = 0.005              # raise for fewer/faster reference features
MIN_GOOD_MATCHES = 6
MATCH_RATIO_THRESHOLD = 0.75
ORB_NUM_FEATURES = 2000
MATCH_DISTANCE_THRESHOLD = 300
MIN_VO_MATCHES = 8
ROBUST_VO = True   # RANSAC + movement measured at the image centre (False = old Kabsch)

# --- satellite fix verification (a fix is used ONLY if it passes all of these) -------------
SAT_VERIFY = True                    # False = old behaviour (plain average of every match)
SAT_RANSAC_THRESHOLD_M = 5.0         # a match agrees with the fit if it lands within this many metres
SAT_MIN_INLIERS = 10                 # at least this many matches must agree on ONE position
SAT_MIN_INLIER_RATIO = 0.25          # ... and be at least this share of all matches
SAT_SCALE_TOLERANCE = 0.30           # fitted map scale must be within +-30% of the expected scale
SAT_MAX_ROTATION_ERR_DEG = 30.0      # fitted rotation must match heading + mounting offset within this
SAT_MAX_JUMP_M = 60.0                # reject a fix that moves the position more than this ...
SAT_STRONG_INLIERS = 30              # ... unless it is very strong: this many agreeing matches
SAT_STRONG_RATIO = 0.5               # ... and at least this share of all matches (lets the system
                                     #     recover when VO has drifted further than SAT_MAX_JUMP_M)


# =============================================================
# Geo helpers
# =============================================================

def haversine_distance_m(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def haversine_bearing_deg(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_lambda = math.radians(lon2 - lon1)
    x = math.sin(d_lambda) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(d_lambda)
    return math.degrees(math.atan2(x, y)) % 360


def calculate_gsd(altitude_m, horizontal_fov_deg, image_width_px):
    fov_rad = math.radians(horizontal_fov_deg)
    ground_width_m = 2 * altitude_m * math.tan(fov_rad / 2)
    return ground_width_m / image_width_px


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
    return -decimal if direction in ("S", "W") else decimal


# =============================================================
# Telemetry / video frame extraction
# =============================================================

def load_telemetry(path):
    """Loads an airdata.com CSV, returns list of rows with elapsed_sec,
    datetime, lat, lon, altitude_m (MSL, feet->meters), compass_heading_deg,
    gimbal_heading_deg, is_video flag."""
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [n.strip() for n in reader.fieldnames]
        for row in reader:
            try:
                rows.append({
                    "elapsed_sec": float(row["time(millisecond)"]) / 1000,
                    "datetime": row["datetime(utc)"],
                    "lat": float(row["latitude"]),
                    "lon": float(row["longitude"]),
                    "altitude_msl_m": float(row["altitude(feet)"]) * 0.3048,
                    "compass_heading_deg": float(row["compass_heading(degrees)"]),
                    "gimbal_heading_deg": float(row["gimbal_heading(degrees)"]),
                    "is_video": row.get("isVideo", "").strip(),
                })
            except (ValueError, KeyError):
                continue
    return rows


def find_recording_windows(telemetry_rows):
    """Returns ALL isVideo=1 recording windows found, in chronological order,
    as a list of (start_sec, end_sec) tuples. Does NOT guess which one you
    want - always inspect/pick explicitly (see extract_frames)."""
    windows = []
    start = None
    prev = None
    for row in telemetry_rows:
        if prev is not None and row["is_video"] != prev:
            if row["is_video"] == "1":
                start = row["elapsed_sec"]
            elif row["is_video"] == "0" and start is not None:
                windows.append((start, row["elapsed_sec"]))
                start = None
        prev = row["is_video"]
    return windows


def find_nearest_telemetry(target_elapsed_sec, telemetry_rows):
    return min(telemetry_rows, key=lambda r: abs(r["elapsed_sec"] - target_elapsed_sec))


def extract_frames(video_path, telemetry_rows, window_number, num_frames,
                    true_agl_altitude_m, heading_source="gimbal",
                    output_prefix="frame", output_metadata_csv="frames_metadata.csv"):
    """
    Extracts num_frames evenly-spaced frames from video_path, matched to the
    specified recording window (1-based) in telemetry_rows. Saves frames as
    <output_prefix>_NNN.jpg and writes a metadata CSV with per-frame
    altitude (TRUE AGL, as given - not MSL), heading, and real GPS.

    heading_source: "gimbal" (recommended - the camera's actual pointing
    direction) or "compass" (aircraft body heading).
    """
    windows = find_recording_windows(telemetry_rows)
    print(f"Found {len(windows)} recording windows:")
    for i, (s, e) in enumerate(windows):
        print(f"  Window {i + 1}: {s:.1f}s to {e:.1f}s (duration: {e - s:.1f}s)")

    if not (1 <= window_number <= len(windows)):
        raise ValueError(f"window_number={window_number} out of range (found {len(windows)} windows)")

    telemetry_start, telemetry_end = windows[window_number - 1]
    telemetry_duration = telemetry_end - telemetry_start
    print(f"Using window {window_number}: {telemetry_start:.1f}s to {telemetry_end:.1f}s")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = video_total_frames / video_fps if video_fps > 0 else 0
    print(f"Video duration: {video_duration:.1f}s ({video_fps:.1f} fps)")

    heading_key = "gimbal_heading_deg" if heading_source == "gimbal" else "compass_heading_deg"

    metadata_rows = []
    for i in range(num_frames):
        video_ts = i * (video_duration / num_frames)
        frame_number = int(video_ts * video_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        if not ret:
            break

        filename = f"{output_prefix}_{i:03d}.jpg"
        cv2.imwrite(filename, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

        telemetry_elapsed = telemetry_start + (video_ts / video_duration) * telemetry_duration
        t = find_nearest_telemetry(telemetry_elapsed, telemetry_rows)

        metadata_rows.append({
            "filename": filename,
            "altitude_m": true_agl_altitude_m,
            "heading_deg": t[heading_key],
            "lat": t["lat"],
            "lon": t["lon"],
        })

    cap.release()

    with open(output_metadata_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "altitude_m", "heading_deg", "lat", "lon"])
        writer.writeheader()
        writer.writerows(metadata_rows)

    print(f"Saved {len(metadata_rows)} frames + '{output_metadata_csv}'")
    return metadata_rows


def load_frame_metadata(path):
    with open(path, "r") as f:
        return list(csv.DictReader(f))


# =============================================================
# Visual Odometry
# =============================================================

def estimate_frame_displacement(frame1_gray, frame2_gray):
    orb = cv2.ORB_create(nfeatures=ORB_NUM_FEATURES)
    kp1, desc1 = orb.detectAndCompute(frame1_gray, None)
    kp2, desc2 = orb.detectAndCompute(frame2_gray, None)
    if desc1 is None or desc2 is None:
        return None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(desc1, desc2)
    good_matches = [m for m in matches if m.distance < MATCH_DISTANCE_THRESHOLD]
    if len(good_matches) < MIN_VO_MATCHES:
        return None

    points1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    points2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

    if ROBUST_VO:
        # Robust version: RANSAC throws away wrong matches and static things in view
        # (drone parts, dirt), and the movement is measured AT THE IMAGE CENTRE.
        # The old Kabsch translation was measured at the top-left corner, so even a
        # 2 degree yaw change between frames added tens of pixels of false movement.
        M, inliers = cv2.estimateAffinePartial2D(
            points2, points1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None or inliers is None or int(inliers.sum()) < MIN_VO_MATCHES:
            return None
        h, w = frame1_gray.shape[:2]
        centre = np.array([w / 2.0, h / 2.0])
        moved = M[:, :2] @ centre + M[:, 2] - centre
        return {"dx_px": float(moved[0]), "dy_px": float(moved[1]),
                "num_matches": int(inliers.sum())}

    centroid1, centroid2 = np.mean(points1, axis=0), np.mean(points2, axis=0)
    H = (points1 - centroid1).T @ (points2 - centroid2)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    translation = centroid1 - (R @ centroid2)

    return {"dx_px": float(translation[0]), "dy_px": float(translation[1]),
            "num_matches": len(good_matches)}


def calculate_scale(altitude_m, terrain_elevation_m=0.0, correction_factor=None):
    if correction_factor is None:
        correction_factor = SCALE_CORRECTION_FACTOR
    return (altitude_m - terrain_elevation_m) * correction_factor


def update_position(current_lat, current_lon, dx_px, dy_px, yaw_deg, scale):
    yaw_rad = math.radians(yaw_deg + CAMERA_MOUNTING_ROTATION_OFFSET_DEG)
    if FLIP_Y_AXIS:
        dy_px = -dy_px

    d_east_m = scale * dx_px * math.cos(yaw_rad) - scale * dy_px * math.sin(yaw_rad)
    d_north_m = scale * dx_px * math.sin(yaw_rad) + scale * dy_px * math.cos(yaw_rad)

    meters_per_deg_lat = 111320.0
    meters_per_deg_lon = 111320.0 * math.cos(math.radians(current_lat))
    return current_lat + d_north_m / meters_per_deg_lat, current_lon + d_east_m / meters_per_deg_lon


# =============================================================
# Satellite (AKAZE) reference index + correction
# =============================================================

def make_akaze(**kwargs):
    """AKAZE detector that works on OpenCV 4.x (cv2.AKAZE_create) and on OpenCV 5.x,
    where AKAZE lives in the contrib package (cv2.xfeatures2d.AKAZE_create)."""
    fn = getattr(cv2, "AKAZE_create", None)
    if fn is None and hasattr(cv2, "xfeatures2d"):
        fn = getattr(cv2.xfeatures2d, "AKAZE_create", None)
    if fn is None:
        raise RuntimeError(
            "This OpenCV has no AKAZE. Install a build that has it, e.g. "
            "pip install 'opencv-contrib-python<5'  (uninstall other opencv-python* first).")
    return fn(**kwargs)


def build_reference_index(reference_path, top_left_lat, top_left_lon,
                           bottom_right_lat, bottom_right_lon,
                           output_path="satellite_reference_index.pkl"):
    reference_img = cv2.imread(reference_path, cv2.IMREAD_GRAYSCALE)
    if reference_img is None:
        raise FileNotFoundError(reference_path)
    ref_height, ref_width = reference_img.shape

    width_m = haversine_distance_m(top_left_lat, top_left_lon, top_left_lat, bottom_right_lon)
    height_m = haversine_distance_m(top_left_lat, top_left_lon, bottom_right_lat, top_left_lon)
    reference_gsd = ((width_m / ref_width) + (height_m / ref_height)) / 2
    print(f"Reference ground coverage: ~{width_m:.1f}m x {height_m:.1f}m, GSD={reference_gsd:.4f} m/px")

    akaze = make_akaze(threshold=AKAZE_THRESHOLD)
    keypoints, descriptors = akaze.detectAndCompute(reference_img, None)
    print(f"Found {len(keypoints)} AKAZE features")

    keypoint_gps, keypoint_pixels = [], []
    for kp in keypoints:
        px, py = kp.pt
        fx, fy = px / ref_width, py / ref_height
        lat = top_left_lat + fy * (bottom_right_lat - top_left_lat)
        lon = top_left_lon + fx * (bottom_right_lon - top_left_lon)
        keypoint_gps.append((lat, lon))
        keypoint_pixels.append((px, py))

    index = {"descriptors": descriptors, "keypoint_gps": keypoint_gps,
             "keypoint_pixels": keypoint_pixels, "ref_width": ref_width,
             "ref_height": ref_height, "reference_gsd": reference_gsd}

    with open(output_path, "wb") as f:
        pickle.dump(index, f)
    print(f"Saved index to {output_path}")
    return index


def load_reference_index(path="satellite_reference_index.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def scale_correct_live_frame(live_frame_gray, current_altitude_m, reference_gsd):
    live_width_px = live_frame_gray.shape[1]
    live_gsd = calculate_gsd(current_altitude_m, CAMERA_HORIZONTAL_FOV_DEG, live_width_px)
    scale_factor = live_gsd / reference_gsd
    h, w = live_frame_gray.shape[:2]
    # Minimum 64px on the short side - AKAZE needs enough size to build its
    # internal scale-space pyramid; below this, resizing crashes with an
    # OpenCV assertion. This is a safety floor, not a meaningful result -
    # if you hit it, altitude/GSD inputs are unrealistic for correction.
    MIN_DIMENSION_PX = 64
    new_w = max(MIN_DIMENSION_PX, int(w * scale_factor))
    new_h = max(MIN_DIMENSION_PX, int(h * scale_factor))
    return cv2.resize(live_frame_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)


def match_frame_to_reference(live_frame_gray, reference_index, current_altitude_m):
    original_width = live_frame_gray.shape[1]
    reference_gsd = reference_index["reference_gsd"]
    scaled_frame = scale_correct_live_frame(live_frame_gray, current_altitude_m, reference_gsd)
    scale_used = scaled_frame.shape[1] / original_width

    akaze = make_akaze()
    live_kp, live_desc = akaze.detectAndCompute(scaled_frame, None)
    if live_desc is None or len(live_kp) == 0:
        return []

    ref_desc = reference_index["descriptors"]
    index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
    flann = cv2.FlannBasedMatcher(index_params, dict(checks=50))
    knn_matches = flann.knnMatch(live_desc, ref_desc, k=2)

    good_matches = []
    for pair in knn_matches:
        if len(pair) == 2:
            best, second = pair
            if best.distance < MATCH_RATIO_THRESHOLD * second.distance:
                rx, ry = live_kp[best.queryIdx].pt
                good_matches.append({
                    "live_pixel": (rx / scale_used, ry / scale_used),
                    "ref_gps": reference_index["keypoint_gps"][best.trainIdx],
                    "ref_pixel": reference_index["keypoint_pixels"][best.trainIdx],
                    "scale_used": scale_used,
                })
    return good_matches


def estimate_corrected_position(good_matches, frame_width, frame_height,
                                 current_gsd_m_per_px, current_heading_deg):
    if len(good_matches) < MIN_GOOD_MATCHES:
        return None

    fcx, fcy = frame_width / 2, frame_height / 2
    heading_rad = math.radians(current_heading_deg + CAMERA_MOUNTING_ROTATION_OFFSET_DEG)

    lats, lons = [], []
    for m in good_matches:
        px, py = m["live_pixel"]
        ref_lat, ref_lon = m["ref_gps"]
        ox, oy = (px - fcx) * current_gsd_m_per_px, (py - fcy) * current_gsd_m_per_px
        if FLIP_Y_AXIS:
            oy = -oy
        east_m = ox * math.cos(heading_rad) - oy * math.sin(heading_rad)
        north_m = ox * math.sin(heading_rad) + oy * math.cos(heading_rad)
        m_per_deg_lat, m_per_deg_lon = 111320.0, 111320.0 * math.cos(math.radians(ref_lat))
        lats.append(ref_lat - north_m / m_per_deg_lat)
        lons.append(ref_lon - east_m / m_per_deg_lon)

    return {"lat": float(np.mean(lats)), "lon": float(np.mean(lons)),
            "num_matches": len(good_matches),
            "agreement_std_deg": max(float(np.std(lats)), float(np.std(lons)))}


def _px_to_gps_map(reference_index):
    """The reference map is a linear map from pixel to lat/lon. Fit it once from the keypoints."""
    m = reference_index.get("_px2gps")
    if m is None:
        px = np.array(reference_index["keypoint_pixels"], dtype=np.float64)
        gp = np.array(reference_index["keypoint_gps"], dtype=np.float64)
        b_lat = np.polyfit(px[:, 1], gp[:, 0], 1)        # lat = b0*y + b1
        b_lon = np.polyfit(px[:, 0], gp[:, 1], 1)        # lon = b0*x + b1
        m = (b_lat, b_lon)
        reference_index["_px2gps"] = m
    return m


def estimate_position_verified(good_matches, frame_width, frame_height,
                               reference_index, current_heading_deg):
    """Geometrically verified satellite fix.

    All matches must agree on ONE similarity transform (shift + rotation + scale) between
    the live picture and the map (RANSAC). The position is where the picture centre lands on
    the map. Returns a dict with "accepted" True/False, a "reason" when rejected, and the
    numbers behind the decision. Wrong matches (similar roofs, repeated textures) cannot
    agree with each other, so they are thrown away instead of being averaged in."""
    n = len(good_matches)
    out = {"accepted": False, "reason": "", "matches": n, "inliers": 0,
           "scale_ratio": float("nan"), "rot_err_deg": float("nan"),
           "lat": None, "lon": None}
    if n < SAT_MIN_INLIERS:
        out["reason"] = f"only {n} matches"
        return out

    src = np.array([m["live_pixel"] for m in good_matches], dtype=np.float32)
    dst = np.array([m["ref_pixel"] for m in good_matches], dtype=np.float32)
    thr_px = max(2.0, SAT_RANSAC_THRESHOLD_M / reference_index["reference_gsd"])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                          ransacReprojThreshold=thr_px, maxIters=3000,
                                          confidence=0.995)
    if M is None or inl is None:
        out["reason"] = "no consistent fit"
        return out
    n_in = int(inl.sum())
    out["inliers"] = n_in
    if n_in < SAT_MIN_INLIERS:
        out["reason"] = f"only {n_in} agreeing matches"
        return out
    if n_in < SAT_MIN_INLIER_RATIO * n:
        out["reason"] = f"agreeing {n_in}/{n} too few"
        return out

    s_fit = math.hypot(M[0, 0], M[1, 0])
    s_expect = good_matches[0]["scale_used"]          # live px -> map px
    out["scale_ratio"] = s_fit / s_expect
    if abs(out["scale_ratio"] - 1.0) > SAT_SCALE_TOLERANCE:
        out["reason"] = f"scale off x{out['scale_ratio']:.2f}"
        return out

    if FLIP_Y_AXIS:
        # the live->map rotation must equal minus (heading + mounting offset)
        theta = math.degrees(math.atan2(M[1, 0], M[0, 0]))
        expect = -(current_heading_deg + CAMERA_MOUNTING_ROTATION_OFFSET_DEG)
        err = ((theta - expect + 180.0) % 360.0) - 180.0
        out["rot_err_deg"] = err
        if abs(err) > SAT_MAX_ROTATION_ERR_DEG:
            out["reason"] = f"rotation off {err:+.0f} deg"
            return out

    cx, cy = frame_width / 2.0, frame_height / 2.0
    mx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
    my = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
    b_lat, b_lon = _px_to_gps_map(reference_index)
    out["lat"] = float(b_lat[0] * my + b_lat[1])
    out["lon"] = float(b_lon[0] * mx + b_lon[1])
    out["accepted"] = True
    return out


def remove_measured_bias(lat, lon):
    return lat - MEASURED_BIAS_LAT_DEG, lon - MEASURED_BIAS_LON_DEG


def apply_correction(vo_lat, vo_lon, correction, blend_weight=0.3):
    return (vo_lat + blend_weight * (correction["lat"] - vo_lat),
            vo_lon + blend_weight * (correction["lon"] - vo_lon))


# =============================================================
# Calibration routines
# =============================================================

def calibrate_scale(frames_metadata, min_real_dist_m=2.0):
    """Returns the median implied SCALE_CORRECTION_FACTOR from a frame sequence
    with known real GPS (frames_metadata rows must have lat/lon/altitude_m)."""
    prev_gray = cv2.imread(frames_metadata[0]["filename"], cv2.IMREAD_GRAYSCALE)
    implied = []
    for i in range(1, len(frames_metadata)):
        curr_gray = cv2.imread(frames_metadata[i]["filename"], cv2.IMREAD_GRAYSCALE)
        disp = estimate_frame_displacement(prev_gray, curr_gray)
        real_dist = haversine_distance_m(
            float(frames_metadata[i - 1]["lat"]), float(frames_metadata[i - 1]["lon"]),
            float(frames_metadata[i]["lat"]), float(frames_metadata[i]["lon"]))
        if disp is not None:
            pixel_disp = math.hypot(disp["dx_px"], disp["dy_px"])
            altitude = float(frames_metadata[i]["altitude_m"])
            if pixel_disp > 3.0 and real_dist > min_real_dist_m:
                implied.append(real_dist / (altitude * pixel_disp))
        prev_gray = curr_gray
    return statistics.median(implied) if implied else None


def calibrate_rotation(frames_metadata, flip_y=True):
    """Returns the recommended CAMERA_MOUNTING_ROTATION_OFFSET_DEG (already
    sign-corrected: apply directly, no further flipping needed) from a frame
    sequence with known real GPS/heading."""
    prev_gray = cv2.imread(frames_metadata[0]["filename"], cv2.IMREAD_GRAYSCALE)
    vectors = []
    for i in range(1, len(frames_metadata)):
        curr_gray = cv2.imread(frames_metadata[i]["filename"], cv2.IMREAD_GRAYSCALE)
        disp = estimate_frame_displacement(prev_gray, curr_gray)
        real_lat1, real_lon1 = float(frames_metadata[i - 1]["lat"]), float(frames_metadata[i - 1]["lon"])
        real_lat2, real_lon2 = float(frames_metadata[i]["lat"]), float(frames_metadata[i]["lon"])
        real_dist = haversine_distance_m(real_lat1, real_lon1, real_lat2, real_lon2)

        if disp is not None and real_dist > 0.00002:
            heading = float(frames_metadata[i]["heading_deg"])
            dx, dy = disp["dx_px"], disp["dy_px"]
            if flip_y:
                dy = -dy
            yaw_rad = math.radians(heading)
            east = dx * math.cos(yaw_rad) - dy * math.sin(yaw_rad)
            north = dx * math.sin(yaw_rad) + dy * math.cos(yaw_rad)
            vo_bearing = math.degrees(math.atan2(east, north)) % 360
            real_bearing = haversine_bearing_deg(real_lat1, real_lon1, real_lat2, real_lon2)
            needed_offset = (real_bearing - vo_bearing) % 360
            vectors.append((math.cos(math.radians(needed_offset)), math.sin(math.radians(needed_offset))))
        prev_gray = curr_gray

    if not vectors:
        return None
    avg_x = sum(v[0] for v in vectors) / len(vectors)
    avg_y = sum(v[1] for v in vectors) / len(vectors)
    printed_value = math.degrees(math.atan2(avg_y, avg_x)) % 360
    if printed_value > 180:
        printed_value -= 360
    return -printed_value


def calibrate_bias(frames_metadata, reference_index, sample_indices):
    """Returns (bias_lat_deg, bias_lon_deg) measured from a spread of frames
    with known real GPS, matched against the reference map."""
    lat_offsets, lon_offsets = [], []
    for idx in sample_indices:
        if idx >= len(frames_metadata):
            continue
        fd = frames_metadata[idx]
        frame = cv2.imread(fd["filename"], cv2.IMREAD_GRAYSCALE)
        if frame is None:
            continue
        altitude, heading = float(fd["altitude_m"]), float(fd["heading_deg"])
        matches = match_frame_to_reference(frame, reference_index, altitude)
        if not matches:
            continue
        h, w = frame.shape
        gsd = calculate_gsd(altitude, CAMERA_HORIZONTAL_FOV_DEG, w)
        correction = estimate_corrected_position(matches, w, h, gsd, heading)
        if correction is None:
            continue
        lat_offsets.append(correction["lat"] - float(fd["lat"]))
        lon_offsets.append(correction["lon"] - float(fd["lon"]))

    if not lat_offsets:
        return None
    return sum(lat_offsets) / len(lat_offsets), sum(lon_offsets) / len(lon_offsets)
