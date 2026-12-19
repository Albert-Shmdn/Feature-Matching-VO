"""
live_pipeline.py
=============================================================
The real-time version of everything built and validated in this project:
continuously captures camera frames, runs VO + adaptive satellite
correction, and streams the resulting position estimate to the Pixhawk
via GPS_INPUT.

BEFORE RUNNING THIS ON REAL HARDWARE:
  1. Confirm pixhawk_interface.py's standalone test succeeds first
  2. Confirm your reference map + satellite_reference_index.pkl are built
     for the area you're actually about to fly over
  3. Start with NO PROPELLERS attached - test powered-on-the-bench first,
     then tethered/supervised, before any real flight
"""

import cv2
import time
import gps_denied_core as core
from pixhawk_interface import PixhawkInterface

# =============================================================
# CONFIG
# =============================================================

CAMERA_INDEX = "http://192.168.0.109:8080/video"  # user's actual phone IP Webcam stream
CAMERA_WIDTH, CAMERA_HEIGHT = 1920, 1080

PIXHAWK_CONNECTION = "udpin:127.0.0.1:14551"   # matches the working SITL test
PIXHAWK_BAUD = 115200

START_LAT = 24.792712
START_LON = 93.966242

SATELLITE_CORRECTION_INTERVAL = 10

# Skip satellite correction entirely below this altitude - indoor/bench
# testing produces near-zero, noisy barometer readings with no real
# "above ground" meaning, which crashes the scale-correction math (tries
# to resize the camera frame down to ~1 pixel). Real outdoor flight
# altitudes will always be well above this.
MIN_ALTITUDE_FOR_CORRECTION_M = 5.0  # TEMPORARILY lowered for indoor bench testing,
                                       # since observed indoor altitude tops ~9m.
                                       # Raise back to 10+ for real outdoor flight.

# --- BENCH TEST OVERRIDE ---
# Ignore the real (meaningless indoor) barometer reading entirely and
# pretend we're at a realistic flight altitude - tests the full VO scale
# math + satellite correction mechanics properly, indoors, on the bench.
# MUST be set back to None before any real flight - this bypasses real
# altitude entirely.
FAKE_ALTITUDE_OVERRIDE_M = 224.0   # set to None to use real Pixhawk altitude
ADAPTIVE_HEADING_THRESHOLD_DEG = 8.0
MIN_CORRECTION_INTERVAL = 3
BLEND_WEIGHT = 0.35

POSITION_SEND_RATE_HZ = 5


def main():
    print("Loading satellite reference index...")
    reference_index = core.load_reference_index()

    print("Connecting to Pixhawk...")
    pixhawk = PixhawkInterface(PIXHAWK_CONNECTION, baud=PIXHAWK_BAUD)
    pixhawk.request_data_streams()
    if not pixhawk.wait_for_valid_telemetry():
        raise RuntimeError("No telemetry from Pixhawk - check connection before proceeding")

    print("Opening camera...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    current_lat, current_lon = START_LAT, START_LON
    frames_since_correction, cumulative_heading_change = 0, 0.0

    ret, prev_frame = cap.read()
    if not ret:
        raise RuntimeError("Could not read initial frame from camera")
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    pixhawk.update()
    prev_heading = pixhawk.get_heading_deg() or 0.0

    last_send_time = 0.0
    estimated_path = [(current_lat, current_lon)]   # tracks every position for the final map

    if FAKE_ALTITUDE_OVERRIDE_M is not None:
        print("=" * 60)
        print(f"WARNING: FAKE_ALTITUDE_OVERRIDE_M is ACTIVE ({FAKE_ALTITUDE_OVERRIDE_M}m)")
        print("Real barometer altitude is being IGNORED. BENCH TEST ONLY.")
        print("Set FAKE_ALTITUDE_OVERRIDE_M = None before any real flight.")
        print("=" * 60)

    print(f"\nStarting live loop from {current_lat:.6f}, {current_lon:.6f}\n")

    try:
        while True:
            pixhawk.update(timeout=0.01)
            altitude_m = pixhawk.get_altitude_m()
            heading_deg = pixhawk.get_heading_deg()

            if FAKE_ALTITUDE_OVERRIDE_M is not None:
                altitude_m = FAKE_ALTITUDE_OVERRIDE_M

            if altitude_m is None or heading_deg is None:
                print("Waiting for valid altitude/heading...")
                time.sleep(0.1)
                continue

            ret, frame = cap.read()
            if not ret:
                print("Camera read failed, skipping frame")
                continue
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            disp = core.estimate_frame_displacement(prev_gray, curr_gray)
            if disp is not None:
                scale = core.calculate_scale(altitude_m)
                current_lat, current_lon = core.update_position(
                    current_lat, current_lon, disp["dx_px"], disp["dy_px"], heading_deg, scale
                )

            heading_delta = abs((heading_deg - prev_heading + 180) % 360 - 180)
            cumulative_heading_change += heading_delta
            prev_heading = heading_deg
            frames_since_correction += 1

            should_correct = (
                altitude_m >= MIN_ALTITUDE_FOR_CORRECTION_M and
                frames_since_correction >= MIN_CORRECTION_INTERVAL and
                (cumulative_heading_change >= ADAPTIVE_HEADING_THRESHOLD_DEG or
                 frames_since_correction >= SATELLITE_CORRECTION_INTERVAL)
            )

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
                            current_lat, current_lon, correction, blend_weight=BLEND_WEIGHT
                        )
                        print(f"[correction] {len(matches)} matches -> "
                              f"{current_lat:.6f}, {current_lon:.6f}")
                frames_since_correction, cumulative_heading_change = 0, 0.0

            now = time.time()
            if now - last_send_time >= (1.0 / POSITION_SEND_RATE_HZ):
                pixhawk.send_global_vision_position_estimate(current_lat, current_lon, altitude_m)
                last_send_time = now
                print(f"[sent] {current_lat:.6f}, {current_lon:.6f}  alt={altitude_m:.1f}m")

            estimated_path.append((current_lat, current_lon))
            prev_gray = curr_gray

    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        cap.release()
        pixhawk.close()
        _save_flight_path_map(estimated_path)


def _save_flight_path_map(estimated_path):
    """Saves an interactive map of the estimated flight path, generated
    when the live loop ends (Ctrl+C or error) - no ground truth available
    here, this is purely the system's own live belief of where it went."""
    if len(estimated_path) < 2:
        print("Not enough positions recorded to plot a path.")
        return

    import folium

    avg_lat = sum(p[0] for p in estimated_path) / len(estimated_path)
    avg_lon = sum(p[1] for p in estimated_path) / len(estimated_path)

    fmap = folium.Map(
        location=[avg_lat, avg_lon], zoom_start=18,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics, and the GIS User Community"
    )

    folium.PolyLine(estimated_path, color="blue", weight=4,
                     tooltip="Estimated flight path (live run)").add_to(fmap)
    folium.Marker(estimated_path[0], popup="Start",
                  icon=folium.Icon(color="green")).add_to(fmap)
    folium.Marker(estimated_path[-1], popup="End (when stopped)",
                  icon=folium.Icon(color="red")).add_to(fmap)

    output_path = "live_flight_path.html"
    fmap.save(output_path)
    print(f"\nSaved flight path to '{output_path}' - open in your browser to view.")
    print(f"Recorded {len(estimated_path)} positions.")


if __name__ == "__main__":
    main()
