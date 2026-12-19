"""
Extract Test Photos for Satellite Correction Testing
=============================================================
Automatically:
  1. Finds when video recording actually started/stopped, using the
     telemetry's own isVideo flag (ground truth - no manual timestamp
     guessing needed, same trick that fixed our earlier alignment bugs)
  2. Extracts N evenly-spaced frames across that video, labeled
     test_photo_1.jpg, test_photo_2.jpg, ...
  3. Looks up each photo's real altitude, heading, and GPS position from
     telemetry, saving it all to test_photos_metadata.csv for easy use
     with test_satellite_correction.py
"""

import cv2
import csv

VIDEO_PATH = "satellite_test_flight.mp4"   # rename your video to this, or edit this path
AIRDATA_CSV = "flight_telemetry.csv"        # rename your new airdata export to this
NUM_TEST_PHOTOS = 5                          # how many evenly-spaced photos to extract
METADATA_OUTPUT_CSV = "test_photos_metadata.csv"


def load_telemetry(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for row in reader:
            try:
                rows.append({
                    "elapsed_sec": float(row["time(millisecond)"]) / 1000,
                    "datetime": row["datetime(utc)"],
                    "lat": float(row["latitude"]),
                    "lon": float(row["longitude"]),
                    "altitude_m": float(row["altitude(feet)"]) * 0.3048,
                    "heading_deg": float(row["compass_heading(degrees)"]),
                    "is_video": row.get("isVideo", "").strip(),
                })
            except (ValueError, KeyError):
                continue
    return rows


def find_video_recording_window(telemetry_rows):
    """Finds the LAST (start, stop) isVideo=1 recording window in the
    telemetry - i.e. the most recent recording, assumed to be your test
    flight's video (if you recorded more than once, adjust as needed)."""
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

    if not windows:
        return None
    return windows[-1]  # most recent recording


def find_nearest_telemetry(target_elapsed_sec, telemetry_rows):
    return min(telemetry_rows, key=lambda r: abs(r["elapsed_sec"] - target_elapsed_sec))


def main():
    print("Loading telemetry...")
    telemetry_rows = load_telemetry(AIRDATA_CSV)
    print(f"Loaded {len(telemetry_rows)} telemetry rows")

    recording_window = find_video_recording_window(telemetry_rows)
    if recording_window is None:
        raise RuntimeError(
            "Could not find any isVideo recording window in the telemetry - "
            "check the CSV has real 0/1 values in the isVideo column."
        )

    telemetry_start_sec, telemetry_end_sec = recording_window
    telemetry_duration = telemetry_end_sec - telemetry_start_sec
    print(f"\nFound video recording window: {telemetry_start_sec:.1f}s to "
          f"{telemetry_end_sec:.1f}s after takeoff (duration: {telemetry_duration:.1f}s)")

    print(f"\nOpening video: {VIDEO_PATH}")
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {VIDEO_PATH}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = video_total_frames / video_fps if video_fps > 0 else 0
    print(f"Video duration: {video_duration:.1f}s ({video_fps:.1f} fps)")

    metadata_rows = []

    for i in range(NUM_TEST_PHOTOS):
        fraction = (i + 0.5) / NUM_TEST_PHOTOS
        video_timestamp_sec = fraction * video_duration

        frame_number = int(video_timestamp_sec * video_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        if not ret:
            print(f"  Warning: could not read frame at {video_timestamp_sec:.1f}s, skipping")
            continue

        photo_number = i + 1
        filename = f"test_photo_{photo_number}.jpg"
        cv2.imwrite(filename, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

        telemetry_elapsed = telemetry_start_sec + (video_timestamp_sec / video_duration) * telemetry_duration
        telemetry = find_nearest_telemetry(telemetry_elapsed, telemetry_rows)

        metadata_rows.append({
            "filename": filename,
            "altitude_m": round(telemetry["altitude_m"], 2),
            "heading_deg": telemetry["heading_deg"],
            "lat": telemetry["lat"],
            "lon": telemetry["lon"],
        })

        print(f"  Saved {filename} - altitude={telemetry['altitude_m']:.1f}m, "
              f"heading={telemetry['heading_deg']}, "
              f"GPS=({telemetry['lat']:.6f}, {telemetry['lon']:.6f})")

    cap.release()

    with open(METADATA_OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "altitude_m", "heading_deg", "lat", "lon"])
        writer.writeheader()
        writer.writerows(metadata_rows)

    print(f"\nSaved {len(metadata_rows)} test photos and their metadata to '{METADATA_OUTPUT_CSV}'")
    print("Use these values directly in test_satellite_correction.py for each photo.")


if __name__ == "__main__":
    main()
