"""
GPS-Denied Flight Replica - No CSV, No Ground Truth
=============================================================
This replicates the REAL operational scenario: you have ONE known GPS
position (your last fix before "losing" GPS, or your takeoff point),
then navigate using ONLY:
  - Your camera frames (in order)
  - Barometric altitude (you provide - in a real flight this comes live
    from the Pixhawk, not a CSV)
  - Compass heading (same - live from the flight controller)
  - The pre-loaded, offline-built reference map (satellite_reference_index.pkl)

NO GPS is used anywhere after the single starting point. There is no
green "ground truth" line in the output, because in a real GPS-denied
flight you wouldn't have one either - this script's whole point is to
show you ONLY what the system itself believes, nothing more.
"""

import cv2
import glob
import os

from visual_odometry import estimate_frame_displacement, calculate_scale, update_position
from satellite_correction import (
    load_reference_index, match_frame_to_reference,
    estimate_corrected_position, remove_measured_bias, apply_correction,
    calculate_gsd, CAMERA_HORIZONTAL_FOV_DEG,
)

# =============================================================
# CONFIG - fill these in yourself, no CSV needed
# =============================================================

FRAMES_FOLDER = "."   # your vo80_frame_*.jpg files are already here, in the Py folder
FRAME_FILE_PATTERN = "vo80_frame_*.jpg"

START_LAT = 24.792394   # this flight's actual starting position
START_LON = 93.966728

CONSTANT_ALTITUDE_M = 224.0   # confirmed true AGL for this flight
CONSTANT_HEADING_DEG = 293.5  # fallback used for any frame not listed in HEADING_FILE

# Optional LIGHTWEIGHT heading file - NOT a full telemetry export, just a
# simple two-column text file, one line per frame:
#   vo80_frame_000.jpg,293.5
#   vo80_frame_001.jpg,294.1
#   vo80_frame_002.jpg,292.8
# Leave as None to just use CONSTANT_HEADING_DEG for every frame instead.
HEADING_FILE = "headings.txt"

ALTITUDE_PER_FRAME = {}
HEADING_PER_FRAME = {}

SATELLITE_CORRECTION_INTERVAL = 50
BLEND_WEIGHT = 0.05


def load_heading_file(path):
    """Loads a simple filename,heading_deg text file into a dict keyed by
    filename - much lighter than a full airdata.com telemetry export, for
    when you only want to attach per-frame heading (not full GPS/altitude
    telemetry)."""
    headings_by_filename = {}
    if path is None or not os.path.exists(path):
        return headings_by_filename

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or "," not in line:
                continue
            filename, heading_str = line.split(",", 1)
            try:
                headings_by_filename[filename.strip()] = float(heading_str.strip())
            except ValueError:
                continue

    print(f"Loaded {len(headings_by_filename)} per-frame headings from '{path}'")
    return headings_by_filename


def get_altitude(frame_index):
    return ALTITUDE_PER_FRAME.get(frame_index, CONSTANT_ALTITUDE_M)


def get_heading(frame_index, frame_filename, headings_by_filename):
    # Priority: lightweight heading file > HEADING_PER_FRAME dict > constant fallback
    basename = os.path.basename(frame_filename)
    if basename in headings_by_filename:
        return headings_by_filename[basename]
    return HEADING_PER_FRAME.get(frame_index, CONSTANT_HEADING_DEG)


def run_gps_denied_replica():
    frame_paths = sorted(glob.glob(os.path.join(FRAMES_FOLDER, FRAME_FILE_PATTERN)))
    headings_by_filename = load_heading_file(HEADING_FILE)
    if not frame_paths:
        raise FileNotFoundError(f"No frames found in '{FRAMES_FOLDER}' matching '{FRAME_FILE_PATTERN}'")

    print(f"Found {len(frame_paths)} frames in '{FRAMES_FOLDER}'")
    print(f"Starting position (last known GPS fix): {START_LAT:.6f}, {START_LON:.6f}\n")

    print("Loading satellite reference index (built offline, before flight)...")
    reference_index = load_reference_index()

    current_lat, current_lon = START_LAT, START_LON
    estimated_path = [(current_lat, current_lon)]

    prev_frame_gray = cv2.imread(frame_paths[0], cv2.IMREAD_GRAYSCALE)

    print(f"\n{'Frame':<30}{'Estimated Lat':<16}{'Estimated Lon':<16}{'Source'}")
    print(f"{frame_paths[0]:<30}{current_lat:<16.6f}{current_lon:<16.6f}{'starting fix'}")

    for i in range(1, len(frame_paths)):
        curr_frame_gray = cv2.imread(frame_paths[i], cv2.IMREAD_GRAYSCALE)
        altitude_m = get_altitude(i)
        heading_deg = get_heading(i, frame_paths[i], headings_by_filename)

        source = "VO"

        displacement = estimate_frame_displacement(prev_frame_gray, curr_frame_gray)
        if displacement is not None:
            scale = calculate_scale(altitude_m, terrain_elevation_m=0.0)
            current_lat, current_lon = update_position(
                current_lat, current_lon, displacement["dx_px"], displacement["dy_px"],
                heading_deg, scale
            )

        if i % SATELLITE_CORRECTION_INTERVAL == 0:
            frame_height, frame_width = curr_frame_gray.shape
            matches = match_frame_to_reference(curr_frame_gray, reference_index, altitude_m)

            if len(matches) > 0:
                current_gsd = calculate_gsd(altitude_m, CAMERA_HORIZONTAL_FOV_DEG, frame_width)
                correction = estimate_corrected_position(
                    matches, frame_width, frame_height, current_gsd, heading_deg
                )
                if correction is not None:
                    bias_lat, bias_lon = remove_measured_bias(correction["lat"], correction["lon"])
                    correction["lat"], correction["lon"] = bias_lat, bias_lon
                    current_lat, current_lon = apply_correction(
                        current_lat, current_lon, correction, blend_weight=BLEND_WEIGHT
                    )
                    source = f"VO+SAT ({len(matches)} matches)"

        estimated_path.append((current_lat, current_lon))
        print(f"{os.path.basename(frame_paths[i]):<30}{current_lat:<16.6f}{current_lon:<16.6f}{source}")

        prev_frame_gray = curr_frame_gray

    print(f"\n>>> FINAL ESTIMATED POSITION: {current_lat:.6f}, {current_lon:.6f}")
    print(f">>> (No ground truth available - this is the system's own belief, unverified)")

    plot_estimated_path(estimated_path)


def plot_estimated_path(estimated_path):
    import folium

    avg_lat = sum(p[0] for p in estimated_path) / len(estimated_path)
    avg_lon = sum(p[1] for p in estimated_path) / len(estimated_path)

    fmap = folium.Map(
        location=[avg_lat, avg_lon],
        zoom_start=17,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics, and the GIS User Community"
    )

    folium.PolyLine(estimated_path, color="blue", weight=4, opacity=0.9,
                     tooltip="Estimated path (VO + satellite correction, no GPS)").add_to(fmap)
    for lat, lon in estimated_path:
        folium.CircleMarker([lat, lon], radius=5, color="blue", fill=True, fill_color="blue").add_to(fmap)

    folium.Marker(estimated_path[0], popup="Starting fix (known)",
                  icon=folium.Icon(color="green")).add_to(fmap)
    folium.Marker(estimated_path[-1], popup="Final estimated position",
                  icon=folium.Icon(color="red")).add_to(fmap)

    output_path = "gps_denied_estimated_path.html"
    fmap.save(output_path)
    print(f"\nSaved map to '{output_path}' - open in your browser to view.")


if __name__ == "__main__":
    run_gps_denied_replica()
