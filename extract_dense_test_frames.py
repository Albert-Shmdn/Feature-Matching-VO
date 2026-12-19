"""
Extract Dense Frame Sequence for VO Testing
=============================================================
Extracts CLOSELY-SPACED frames from your 224m test flight video (not
just a handful of sparse photos) - this gives VO the high frame-to-frame
overlap it actually needs to work well, unlike the 5 sparse test photos
used earlier.

Same auto-detection approach as before (isVideo flag = ground truth for
video timing), but now saves TRUE AGL altitude directly in the metadata
(224m, pilot-confirmed) instead of the raw MSL value that caused bugs
before.
"""

import cv2
import csv

VIDEO_PATH = "satellite_test_flight.mp4"
AIRDATA_CSV = "flight_telemetry.csv"    # make sure this is the Sept 5th flight's CSV
OUTPUT_METADATA_CSV = "dense_frames_metadata.csv"

FRAME_INTERVAL_SECONDS = 0.3   # closer spacing = more overlap = better VO matching.
                                 # Lower this further (e.g. 0.2) if VO still struggles;
                                 # raise it (e.g. 0.5) if you want fewer frames/faster runs.

# CONFIRMED true AGL for this whole flight (pilot-reported, level pass) -
# NOT the raw MSL value from telemetry.
TRUE_AGL_ALTITUDE_M = 224.0


def load_telemetry(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for row in reader:
            try:
                rows.append({
                    "elapsed_sec": float(row["time(millisecond)"]) / 1000,
                    "lat": float(row["latitude"]),
                    "lon": float(row["longitude"]),
                    "heading_deg": float(row["compass_heading(degrees)"]),
                    "is_video": row.get("isVideo", "").strip(),
                })
            except (ValueError, KeyError):
                continue
    return rows


def find_video_recording_window(telemetry_rows):
    windows = []
    recording_start = None
    prev_state = None
    for row in telemetry_rows:
        if prev_state is not None and row["is_video"] != prev_state:
            if row["is_video"] == "1":
                recording_start = row["elapsed_sec"]
            elif row["is_video"] == "0" and recording_start is not None:
                windows.append((recording_start, row["elapsed_sec"]))
                recording_start = None
        prev_state = row["is_video"]
    return windows[-1] if windows else None


def find_nearest_telemetry(target_elapsed_sec, telemetry_rows):
    return min(telemetry_rows, key=lambda r: abs(r["elapsed_sec"] - target_elapsed_sec))


def main():
    print("Loading telemetry...")
    telemetry_rows = load_telemetry(AIRDATA_CSV)
    print(f"Loaded {len(telemetry_rows)} telemetry rows")

    recording_window = find_video_recording_window(telemetry_rows)
    if recording_window is None:
        raise RuntimeError("Could not find an isVideo recording window in the telemetry.")

    telemetry_start_sec, telemetry_end_sec = recording_window
    telemetry_duration = telemetry_end_sec - telemetry_start_sec
    print(f"Video recording window: {telemetry_start_sec:.1f}s to {telemetry_end_sec:.1f}s "
          f"after takeoff (duration: {telemetry_duration:.1f}s)")

    print(f"\nOpening video: {VIDEO_PATH}")
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {VIDEO_PATH}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = video_total_frames / video_fps if video_fps > 0 else 0
    print(f"Video duration: {video_duration:.1f}s ({video_fps:.1f} fps)")

    num_frames_to_extract = int(video_duration / FRAME_INTERVAL_SECONDS)
    print(f"Extracting ~{num_frames_to_extract} frames, one every {FRAME_INTERVAL_SECONDS}s\n")

    metadata_rows = []

    for i in range(num_frames_to_extract):
        video_timestamp_sec = i * FRAME_INTERVAL_SECONDS
        frame_number = int(video_timestamp_sec * video_fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        if not ret:
            break

        filename = f"vo_frame_{i:04d}.jpg"
        cv2.imwrite(filename, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

        telemetry_elapsed = telemetry_start_sec + (video_timestamp_sec / video_duration) * telemetry_duration
        telemetry = find_nearest_telemetry(telemetry_elapsed, telemetry_rows)

        metadata_rows.append({
            "filename": filename,
            "altitude_m": TRUE_AGL_ALTITUDE_M,
            "heading_deg": telemetry["heading_deg"],
            "lat": telemetry["lat"],
            "lon": telemetry["lon"],
        })

        if i % 10 == 0:
            print(f"  Saved {filename} ({i+1}/{num_frames_to_extract})")

    cap.release()

    with open(OUTPUT_METADATA_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "altitude_m", "heading_deg", "lat", "lon"])
        writer.writeheader()
        writer.writerows(metadata_rows)

    print(f"\nSaved {len(metadata_rows)} frames and metadata to '{OUTPUT_METADATA_CSV}'")
    print("Update METADATA_CSV in combined_flight_loop.py to this filename to use them.")


if __name__ == "__main__":
    main()
