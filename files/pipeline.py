"""
pipeline.py
=============================================================
Single entry point for the whole GPS-denied navigation workflow.
Set MODE and the CONFIG values below, then run:  python pipeline.py

MODES:
  "build_reference"   - build the AKAZE reference index from reference.png
  "extract"           - extract frames + metadata from a flight video
  "calibrate_scale"   - measure SCALE_CORRECTION_FACTOR from frames_metadata.csv
  "calibrate_rotation"- measure CAMERA_MOUNTING_ROTATION_OFFSET_DEG
  "calibrate_bias"    - measure satellite-correction bias for this reference map
  "run"               - run the combined VO + satellite correction loop (with
                         ground truth comparison + plots)
  "replica"           - run the genuine GPS-denied replica (no ground truth)

All core logic lives in gps_denied_core.py - this file is just the
per-flight configuration and the glue that calls it.
"""

import gps_denied_core as core
import cv2
import glob
import os

# =============================================================
# MODE - pick one
# =============================================================
MODE = "run"

# =============================================================
# CONFIG - fill in what's relevant for your current MODE
# =============================================================

# --- build_reference ---
REFERENCE_PATH = "reference.png"
REFERENCE_TOP_LEFT_LAT = 24.795867
REFERENCE_TOP_LEFT_LON = 93.969808
REFERENCE_BOTTOM_RIGHT_LAT = 24.788831
REFERENCE_BOTTOM_RIGHT_LON = 93.963444

# --- extract ---
AIRDATA_CSV = "flight_telemetry.csv"
VIDEO_PATH = "satellite_test_flight.mp4"
WINDOW_NUMBER = 1                  # which recording (1-based) - CHECK the printed
                                     # window list before trusting this
NUM_FRAMES_TO_EXTRACT = 80
TRUE_AGL_ALTITUDE_M = 224.0         # real AGL, NOT raw MSL from telemetry
HEADING_SOURCE = "gimbal"           # "gimbal" (recommended) or "compass"
FRAME_OUTPUT_PREFIX = "frame"
METADATA_CSV = "frames_metadata.csv"

# --- run / replica ---
SATELLITE_CORRECTION_INTERVAL = 10   # baseline (max) frames between corrections
ADAPTIVE_HEADING_THRESHOLD_DEG = 8.0 # correct sooner during turns
MIN_CORRECTION_INTERVAL = 3
BLEND_WEIGHT = 0.35

# --- replica only (no CSV/ground truth) ---
REPLICA_FRAMES_FOLDER = "."
REPLICA_FRAME_PATTERN = "frame_*.jpg"
REPLICA_START_LAT = 24.792712
REPLICA_START_LON = 93.966242
REPLICA_CONSTANT_ALTITUDE_M = 224.0
REPLICA_CONSTANT_HEADING_DEG = 2.0
REPLICA_HEADING_FILE = None          # optional lightweight filename,heading.txt


# =============================================================
# Mode implementations
# =============================================================

def run_build_reference():
    core.build_reference_index(
        REFERENCE_PATH, REFERENCE_TOP_LEFT_LAT, REFERENCE_TOP_LEFT_LON,
        REFERENCE_BOTTOM_RIGHT_LAT, REFERENCE_BOTTOM_RIGHT_LON
    )


def run_extract():
    telemetry = core.load_telemetry(AIRDATA_CSV)
    print(f"Loaded {len(telemetry)} telemetry rows")
    core.extract_frames(
        VIDEO_PATH, telemetry, WINDOW_NUMBER, NUM_FRAMES_TO_EXTRACT,
        TRUE_AGL_ALTITUDE_M, heading_source=HEADING_SOURCE,
        output_prefix=FRAME_OUTPUT_PREFIX, output_metadata_csv=METADATA_CSV
    )


def run_calibrate_scale():
    frames = core.load_frame_metadata(METADATA_CSV)
    result = core.calibrate_scale(frames)
    if result is not None:
        print(f"\n>>> Measured SCALE_CORRECTION_FACTOR: {result:.6f}")
        print(f">>> Current value in gps_denied_core.py: {core.SCALE_CORRECTION_FACTOR:.6f}")
        print(f">>> Update SCALE_CORRECTION_FACTOR at the top of gps_denied_core.py if different.")
    else:
        print("Could not calibrate - no usable frame pairs found.")


def run_calibrate_rotation():
    frames = core.load_frame_metadata(METADATA_CSV)
    result = core.calibrate_rotation(frames, flip_y=core.FLIP_Y_AXIS)
    if result is not None:
        print(f"\n>>> Measured CAMERA_MOUNTING_ROTATION_OFFSET_DEG: {result:.1f}")
        print(f">>> Current value in gps_denied_core.py: {core.CAMERA_MOUNTING_ROTATION_OFFSET_DEG:.1f}")
        print(f">>> Update the constant at the top of gps_denied_core.py if meaningfully different.")
    else:
        print("Could not calibrate - no usable frame pairs found.")


def run_calibrate_bias():
    frames = core.load_frame_metadata(METADATA_CSV)
    reference_index = core.load_reference_index()
    sample_indices = list(range(5, len(frames), max(1, len(frames) // 8)))[:8]
    result = core.calibrate_bias(frames, reference_index, sample_indices)
    if result is not None:
        bias_lat, bias_lon = result
        print(f"\n>>> Measured MEASURED_BIAS_LAT_DEG: {bias_lat:.6f}")
        print(f">>> Measured MEASURED_BIAS_LON_DEG: {bias_lon:.6f}")
        print(f">>> Update these two constants at the top of gps_denied_core.py.")
    else:
        print("Could not calibrate - no usable matches found.")


def _combined_loop(frames, reference_index, start_lat, start_lon,
                    get_heading_fn, has_ground_truth):
    current_lat, current_lon = start_lat, start_lon
    vo_only_lat, vo_only_lon = start_lat, start_lon
    estimated_path = [(current_lat, current_lon)]
    vo_only_path = [(vo_only_lat, vo_only_lon)]
    real_path = [(float(frames[0]["lat"]), float(frames[0]["lon"]))] if has_ground_truth else None

    prev_gray = cv2.imread(frames[0]["filename"], cv2.IMREAD_GRAYSCALE)
    frames_since_correction, cumulative_heading_change = 0, 0.0
    prev_heading = get_heading_fn(0)

    for i in range(1, len(frames)):
        curr_gray = cv2.imread(frames[i]["filename"], cv2.IMREAD_GRAYSCALE)
        altitude_m = float(frames[i]["altitude_m"])
        heading_deg = get_heading_fn(i)

        disp = core.estimate_frame_displacement(prev_gray, curr_gray)
        if disp is not None:
            scale = core.calculate_scale(altitude_m)
            current_lat, current_lon = core.update_position(
                current_lat, current_lon, disp["dx_px"], disp["dy_px"], heading_deg, scale)
            vo_only_lat, vo_only_lon = core.update_position(
                vo_only_lat, vo_only_lon, disp["dx_px"], disp["dy_px"], heading_deg, scale)

        heading_delta = abs((heading_deg - prev_heading + 180) % 360 - 180)
        cumulative_heading_change += heading_delta
        prev_heading = heading_deg
        frames_since_correction += 1

        should_correct = (frames_since_correction >= MIN_CORRECTION_INTERVAL and
                           (cumulative_heading_change >= ADAPTIVE_HEADING_THRESHOLD_DEG or
                            frames_since_correction >= SATELLITE_CORRECTION_INTERVAL))

        if should_correct:
            matches = core.match_frame_to_reference(curr_gray, reference_index, altitude_m)
            if matches:
                h, w = curr_gray.shape
                gsd = core.calculate_gsd(altitude_m, core.CAMERA_HORIZONTAL_FOV_DEG, w)
                correction = core.estimate_corrected_position(matches, w, h, gsd, heading_deg)
                if correction is not None:
                    bl, blo = core.remove_measured_bias(correction["lat"], correction["lon"])
                    correction["lat"], correction["lon"] = bl, blo
                    current_lat, current_lon = core.apply_correction(
                        current_lat, current_lon, correction, blend_weight=BLEND_WEIGHT)
                    print(f"  [frame {i}] corrected with {len(matches)} matches")
            frames_since_correction, cumulative_heading_change = 0, 0.0

        estimated_path.append((current_lat, current_lon))
        vo_only_path.append((vo_only_lat, vo_only_lon))
        if has_ground_truth:
            real_path.append((float(frames[i]["lat"]), float(frames[i]["lon"])))
            real_lat, real_lon = float(frames[i]["lat"]), float(frames[i]["lon"])
            vo_err = core.haversine_distance_m(vo_only_lat, vo_only_lon, real_lat, real_lon)
            comb_err = core.haversine_distance_m(current_lat, current_lon, real_lat, real_lon)
            print(f"{frames[i]['filename']:<20} VO-only={vo_err:.1f}m  combined={comb_err:.1f}m")

        prev_gray = curr_gray

    return estimated_path, vo_only_path, real_path


def run_combined():
    frames = core.load_frame_metadata(METADATA_CSV)
    reference_index = core.load_reference_index()
    start_lat, start_lon = float(frames[0]["lat"]), float(frames[0]["lon"])

    estimated_path, vo_only_path, real_path = _combined_loop(
        frames, reference_index, start_lat, start_lon,
        get_heading_fn=lambda i: float(frames[i]["heading_deg"]),
        has_ground_truth=True
    )

    print(f"\nFinal combined: {estimated_path[-1]}")
    print(f"Final VO-only:  {vo_only_path[-1]}")
    print(f"Final real:     {real_path[-1]}")

    _plot_map(real_path, vo_only_path, estimated_path)


def run_replica():
    frame_paths = sorted(glob.glob(os.path.join(REPLICA_FRAMES_FOLDER, REPLICA_FRAME_PATTERN)))
    if not frame_paths:
        raise FileNotFoundError(f"No frames matching {REPLICA_FRAME_PATTERN} in {REPLICA_FRAMES_FOLDER}")

    frames = [{"filename": p, "altitude_m": REPLICA_CONSTANT_ALTITUDE_M} for p in frame_paths]

    headings_by_filename = {}
    if REPLICA_HEADING_FILE and os.path.exists(REPLICA_HEADING_FILE):
        with open(REPLICA_HEADING_FILE) as f:
            for line in f:
                if "," in line:
                    fn, h = line.strip().split(",", 1)
                    headings_by_filename[fn.strip()] = float(h.strip())

    def get_heading(i):
        basename = os.path.basename(frame_paths[i])
        return headings_by_filename.get(basename, REPLICA_CONSTANT_HEADING_DEG)

    reference_index = core.load_reference_index()
    estimated_path, _, _ = _combined_loop(
        frames, reference_index, REPLICA_START_LAT, REPLICA_START_LON,
        get_heading_fn=get_heading, has_ground_truth=False
    )

    print(f"\n>>> FINAL ESTIMATED POSITION (no ground truth): {estimated_path[-1]}")
    _plot_map(None, None, estimated_path)


def _plot_map(real_path, vo_only_path, combined_path):
    import folium

    ref_for_center = real_path or combined_path
    avg_lat = sum(p[0] for p in ref_for_center) / len(ref_for_center)
    avg_lon = sum(p[1] for p in ref_for_center) / len(ref_for_center)

    fmap = folium.Map(
        location=[avg_lat, avg_lon], zoom_start=17,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics, and the GIS User Community"
    )

    if real_path:
        folium.PolyLine(real_path, color="green", weight=4, tooltip="Real GPS").add_to(fmap)
    if vo_only_path:
        folium.PolyLine(vo_only_path, color="red", weight=3, dash_array="10", tooltip="VO-only").add_to(fmap)
    folium.PolyLine(combined_path, color="blue", weight=4, tooltip="Combined").add_to(fmap)

    output_path = "pipeline_map.html"
    fmap.save(output_path)
    print(f"Saved map to '{output_path}'")


# =============================================================
# Entry point
# =============================================================

if __name__ == "__main__":
    dispatch = {
        "build_reference": run_build_reference,
        "extract": run_extract,
        "calibrate_scale": run_calibrate_scale,
        "calibrate_rotation": run_calibrate_rotation,
        "calibrate_bias": run_calibrate_bias,
        "run": run_combined,
        "replica": run_replica,
    }
    if MODE not in dispatch:
        raise ValueError(f"Unknown MODE '{MODE}' - choose from {list(dispatch.keys())}")
    dispatch[MODE]()
