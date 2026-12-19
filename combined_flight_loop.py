"""
Combined Flight Loop: VO + Satellite Correction
=============================================================
This is the real GPS-denied navigation loop - combining both pieces
built so far:

  - Visual Odometry (visual_odometry.py): runs every frame, gives smooth
    continuous position updates, but DRIFTS over time
  - Satellite Correction (satellite_correction.py): runs periodically,
    nudges the drifting VO position back toward ground truth

Demonstrated here on your 5 real test photos (which have known real GPS,
so we can measure how well this combined approach performs) - the same
loop structure works for a real continuous flight later, just with many
more frames and a real barometer/IMU feed instead of hardcoded metadata.
"""

import cv2
import csv
import math

from visual_odometry import (
    estimate_frame_displacement,
    calculate_scale,
    update_position,
)
from satellite_correction import (
    load_reference_index,
    match_frame_to_reference,
    estimate_corrected_position,
    remove_measured_bias,
    apply_correction,
    calculate_gsd,
    CAMERA_HORIZONTAL_FOV_DEG,
)

METADATA_CSV = "frames_80_metadata.csv"

# CONFIRMED true AGL altitude for this whole test flight (pilot-reported,
# level flight). The metadata CSV stores raw MSL altitude instead - see
# note in load_frame_sequence() for why we override it here.
TRUE_AGL_ALTITUDE_M = 224.0

# How often to run satellite correction, in NUMBER OF FRAMES (not seconds).
# With only 5 sparse photos we correct every frame to demonstrate the
# mechanism - on a real continuous flight (many frames/second) you'd set
# this much higher (e.g. every 20-60 frames) since satellite matching is
# heavier than VO and doesn't need to run every frame.
SATELLITE_CORRECTION_INTERVAL = 40  # Used as the MAX interval (baseline, straight
                                     # flight) - see ADAPTIVE settings below for the
                                     # real trigger logic.

# --- Adaptive correction settings ---
# Trigger satellite correction sooner if the drone is turning (heading
# changing quickly) - VO is least reliable during turns (see paper
# discussion + our own 140-frame turn test), so correcting more often
# exactly when needed helps recover faster without over-correcting
# during straight, easy flight.
ADAPTIVE_HEADING_THRESHOLD_DEG = 8.0   # cumulative heading change (deg) since last
                                         # correction that triggers an early correction
MIN_CORRECTION_INTERVAL = 3             # never correct more often than this many
                                         # frames, even during a hard turn (keeps
                                         # compute cost bounded)

# How much to trust a satellite correction vs. the running VO estimate
# when blending (0.5 = equal trust, 1.0 = fully snap to satellite fix)
BLEND_WEIGHT = 0.35  # Moderated from the aggressive test value (0.6) - enough to
                      # meaningfully pull toward each correction without fully
                      # snapping to it and amplifying per-fix noise into zigzag.


def haversine_distance_bearing_deg(lat1, lon1, lat2, lon2):
    """Real-world compass bearing (0=North, 90=East) from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_lambda = math.radians(lon2 - lon1)
    x = math.sin(d_lambda) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(d_lambda)
    return math.degrees(math.atan2(x, y)) % 360


def haversine_distance_m(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def load_frame_sequence(metadata_csv):
    frames = []
    with open(metadata_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frames.append({
                "filename": row["filename"],
                # NOTE: test_photos_metadata.csv stores raw MSL altitude from
                # telemetry (~1027m for this flight), NOT true AGL. The pilot
                # separately confirmed true AGL was 224m for this whole flight
                # (constant, since it was a level pass) - use that instead of
                # the CSV's MSL value, which caused a serious scale bug
                # (live frames being wrongly enlarged to 11000+ pixels).
                "altitude_m": TRUE_AGL_ALTITUDE_M,
                "heading_deg": float(row["heading_deg"]),
                "real_lat": float(row["lat"]),
                "real_lon": float(row["lon"]),
            })
    return frames


def run_combined_loop():
    print("Loading reference index for satellite correction...")
    reference_index = load_reference_index()

    print("Loading frame sequence...")
    frames = load_frame_sequence(METADATA_CSV)
    print(f"Loaded {len(frames)} frames\n")

    # --- Start position: use the FIRST frame's real GPS as our known
    # starting point (in a real GPS-denied mission, this would be your
    # last known GPS fix before losing signal) ---
    current_lat = frames[0]["real_lat"]
    current_lon = frames[0]["real_lon"]

    print(f"Starting position (known): {current_lat:.6f}, {current_lon:.6f}\n")

    prev_frame_gray = cv2.imread(frames[0]["filename"], cv2.IMREAD_GRAYSCALE)

    # Track full position history for plotting afterward
    real_path = [(frames[0]["real_lat"], frames[0]["real_lon"])]
    vo_only_path = [(current_lat, current_lon)]
    combined_path = [(current_lat, current_lon)]

    print(f"{'Frame':<20}{'VO-only error (m)':<20}{'Combined error (m)':<20}")

    # Track both VO-only (no correction) and combined (VO + satellite) paths,
    # so we can see how much satellite correction actually helps
    vo_only_lat, vo_only_lon = current_lat, current_lon

    # --- Adaptive correction tracking ---
    frames_since_correction = 0
    cumulative_heading_change = 0.0
    prev_heading = frames[0]["heading_deg"]

    for i in range(1, len(frames)):
        curr_frame_gray = cv2.imread(frames[i]["filename"], cv2.IMREAD_GRAYSCALE)

        # --- Visual Odometry step (runs every frame) ---
        displacement = estimate_frame_displacement(prev_frame_gray, curr_frame_gray)

        if displacement is not None:
            altitude_m = frames[i]["altitude_m"]
            heading_deg = frames[i]["heading_deg"]
            scale = calculate_scale(altitude_m, terrain_elevation_m=0.0)

            prev_combined_lat, prev_combined_lon = current_lat, current_lon

            # Update BOTH the combined estimate and the VO-only comparison estimate
            current_lat, current_lon = update_position(
                current_lat, current_lon, displacement["dx_px"], displacement["dy_px"],
                heading_deg, scale
            )
            vo_only_lat, vo_only_lon = update_position(
                vo_only_lat, vo_only_lon, displacement["dx_px"], displacement["dy_px"],
                heading_deg, scale
            )

            # --- LIVE DEBUG: compare VO's actual bearing (using the real
            # update_position code path) against real GPS bearing, to verify
            # the fix is genuinely working here, not just in the separate
            # calibration script ---
            vo_bearing_live = haversine_distance_bearing_deg(
                prev_combined_lat, prev_combined_lon, current_lat, current_lon
            )
            real_bearing_live = haversine_distance_bearing_deg(
                frames[i - 1]["real_lat"], frames[i - 1]["real_lon"],
                frames[i]["real_lat"], frames[i]["real_lon"]
            )
            print(f"  [bearing check] VO={vo_bearing_live:.1f}, real={real_bearing_live:.1f}, "
                  f"diff={((real_bearing_live - vo_bearing_live + 180) % 360 - 180):.1f}")

        # --- Track heading change for adaptive triggering ---
        current_heading = frames[i]["heading_deg"]
        heading_delta = abs((current_heading - prev_heading + 180) % 360 - 180)
        cumulative_heading_change += heading_delta
        prev_heading = current_heading
        frames_since_correction += 1

        # --- Satellite correction step (adaptive: sooner during turns) ---
        should_correct = (
            frames_since_correction >= MIN_CORRECTION_INTERVAL and
            (cumulative_heading_change >= ADAPTIVE_HEADING_THRESHOLD_DEG or
             frames_since_correction >= SATELLITE_CORRECTION_INTERVAL)
        )

        if should_correct:
            trigger_reason = ("turn detected" if cumulative_heading_change >= ADAPTIVE_HEADING_THRESHOLD_DEG
                               else "max interval reached")
            print(f"  [adaptive] triggering correction ({trigger_reason}, "
                  f"heading_change={cumulative_heading_change:.1f} deg, "
                  f"frames_since_last={frames_since_correction})")

            altitude_m = frames[i]["altitude_m"]
            heading_deg = frames[i]["heading_deg"]
            frame_height, frame_width = curr_frame_gray.shape

            matches = match_frame_to_reference(curr_frame_gray, reference_index, altitude_m)

            if len(matches) > 0:
                current_gsd = calculate_gsd(altitude_m, CAMERA_HORIZONTAL_FOV_DEG, frame_width)
                correction = estimate_corrected_position(
                    matches, frame_width, frame_height, current_gsd, heading_deg
                )

                if correction is not None:
                    # Remove the known systematic bias, THEN blend into the
                    # running position estimate
                    bias_corrected_lat, bias_corrected_lon = remove_measured_bias(
                        correction["lat"], correction["lon"]
                    )
                    correction["lat"] = bias_corrected_lat
                    correction["lon"] = bias_corrected_lon

                    current_lat, current_lon = apply_correction(
                        current_lat, current_lon, correction, blend_weight=BLEND_WEIGHT
                    )

            # Reset tracking regardless of whether a match was found - we
            # attempted a correction, don't keep accumulating toward another
            # one immediately
            frames_since_correction = 0
            cumulative_heading_change = 0.0

        # --- Compare both estimates against known real GPS (only possible
        # because this is a TEST with known ground truth) ---
        real_lat, real_lon = frames[i]["real_lat"], frames[i]["real_lon"]
        vo_only_error = haversine_distance_m(vo_only_lat, vo_only_lon, real_lat, real_lon)
        combined_error = haversine_distance_m(current_lat, current_lon, real_lat, real_lon)

        print(f"{frames[i]['filename']:<20}{vo_only_error:<20.1f}{combined_error:<20.1f}")

        real_path.append((real_lat, real_lon))
        vo_only_path.append((vo_only_lat, vo_only_lon))
        combined_path.append((current_lat, current_lon))

        prev_frame_gray = curr_frame_gray

    print(f"\nFinal VO-only position:  {vo_only_lat:.6f}, {vo_only_lon:.6f}")
    print(f"Final combined position: {current_lat:.6f}, {current_lon:.6f}")
    print(f"Final real position:     {real_lat:.6f}, {real_lon:.6f}")

    plot_trajectories(real_path, vo_only_path, combined_path)
    plot_trajectories_on_map(real_path, vo_only_path, combined_path)


def plot_trajectories_on_map(real_path, vo_only_path, combined_path):
    """
    Plots the three trajectories on a real interactive map (OpenStreetMap
    tiles) using folium, instead of a plain graph - saves as an HTML file
    you open in your browser, where you can zoom/pan and see the actual
    real-world location.
    """
    import folium

    # Center the map on the real path's average position
    avg_lat = sum(p[0] for p in real_path) / len(real_path)
    avg_lon = sum(p[1] for p in real_path) / len(real_path)

    # Esri World Imagery = real satellite/aerial photography tiles, free to
    # use with attribution (no API key needed) - unlike the default
    # OpenStreetMap tiles, which are street-map style, not satellite photos.
    fmap = folium.Map(
        location=[avg_lat, avg_lon],
        zoom_start=17,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics, and the GIS User Community"
    )

    # Real GPS path - green
    folium.PolyLine(real_path, color="green", weight=4, opacity=0.9,
                     tooltip="Real GPS (ground truth)").add_to(fmap)
    for lat, lon in real_path:
        folium.CircleMarker([lat, lon], radius=5, color="green", fill=True,
                             fill_color="green").add_to(fmap)

    # VO-only path - red, dashed
    folium.PolyLine(vo_only_path, color="red", weight=3, opacity=0.9, dash_array="10",
                     tooltip="VO-only (uncorrected)").add_to(fmap)
    for lat, lon in vo_only_path:
        folium.CircleMarker([lat, lon], radius=4, color="red", fill=True,
                             fill_color="red").add_to(fmap)

    # Combined path - blue
    folium.PolyLine(combined_path, color="blue", weight=4, opacity=0.9,
                     tooltip="Combined (VO + satellite correction)").add_to(fmap)
    for lat, lon in combined_path:
        folium.CircleMarker([lat, lon], radius=5, color="blue", fill=True,
                             fill_color="blue").add_to(fmap)

    # Simple legend (folium doesn't have a built-in one, so add as HTML)
    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 9999;
                background-color: white; padding: 10px; border: 2px solid grey;
                border-radius: 5px; font-size: 14px;">
        <b>Legend</b><br>
        <span style="color:green;">&#9679;</span> Real GPS (ground truth)<br>
        <span style="color:red;">&#9679;</span> VO-only (uncorrected)<br>
        <span style="color:blue;">&#9679;</span> Combined (VO + satellite correction)
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(legend_html))

    output_path = "trajectory_map.html"
    fmap.save(output_path)
    print(f"Saved interactive map to '{output_path}' - open this file in your web browser to view it.")


def plot_trajectories(real_path, vo_only_path, combined_path):
    """
    Plots the real GPS path, VO-only estimated path, and combined
    (VO + satellite correction) path on one chart - same kind of
    trajectory-comparison figure used in the reference paper, to visually
    show how much satellite correction reduces drift versus VO alone.
    """
    import matplotlib.pyplot as plt

    real_lats, real_lons = zip(*real_path)
    vo_lats, vo_lons = zip(*vo_only_path)
    combined_lats, combined_lons = zip(*combined_path)

    plt.figure(figsize=(8, 8))

    # Longitude on X, latitude on Y - a natural "map view" orientation
    plt.plot(real_lons, real_lats, "g-o", label="Real GPS (ground truth)", linewidth=2, markersize=6)
    plt.plot(vo_lons, vo_lats, "r--x", label="VO-only (uncorrected)", linewidth=2, markersize=8)
    plt.plot(combined_lons, combined_lats, "b-s", label="Combined (VO + satellite correction)",
              linewidth=2, markersize=6)

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Flight Path: Ground Truth vs. VO-Only vs. Combined")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis("equal")

    output_path = "trajectory_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved trajectory plot to '{output_path}' - open this file to view it.")


if __name__ == "__main__":
    run_combined_loop()
