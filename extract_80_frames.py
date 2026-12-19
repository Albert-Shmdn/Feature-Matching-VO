"""
Extract Exactly N Frames from Video
=============================================================
Same approach as extract_dense_test_frames.py (auto-detects real video
timing via the isVideo flag, uses confirmed true AGL altitude), but lets
you specify an exact TOTAL frame count instead of a fixed time interval -
frames are spread evenly across the whole video.
"""

import cv2
import csv

VIDEO_PATH = "satellite_test_flight.mp4"
AIRDATA_CSV = "flight_telemetry.csv"
OUTPUT_METADATA_CSV = "frames_80_metadata.csv"

TARGET_FRAME_COUNT = 140

# CONFIRMED true AGL for this flight (pilot-reported, level pass) - NOT
# the raw MSL value from telemetry.
TRUE_AGL_ALTITUDE_M = 224.0

# Which recording (1-based, in chronological order) to use - REQUIRED when
# a flight has multiple videos, since the telemetry doesn't otherwise know
# which one you're actually processing. Set to None to fall back to "last
# window" (risky - only safe if you truly used the final recording).
WINDOW_NUMBER = 1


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
                    "heading_deg": float(row["gimbal_heading(degrees)"]),  # camera's actual
                                       # pointing direction, not the aircraft body's heading -
                                       # these can differ if the gimbal isn't perfectly locked
                                       # to the aircraft nose, which may explain why a fixed
                                       # rotation offset worked at one flight's heading range
                                       # but not another's.
                    "is_video": row.get("isVideo", "").strip(),
                })
            except (ValueError, KeyError):
                continue
    return rows


def find_video_recording_window(telemetry_rows, window_number=None):
    """
    Finds isVideo recording windows in the telemetry. BUG FIX: previously
    this always returned the LAST window found (windows[-1]), silently
    assuming whatever video you're processing must be the most recent
    recording - wrong whenever you have multiple videos from one flight
    and aren't using the last one. Now you can specify exactly which
    recording (1-based, in chronological order) to use via window_number.
    """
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

    print(f"Found {len(windows)} recording windows in telemetry:")
    for i, (s, e) in enumerate(windows):
        print(f"  Window {i + 1}: {s:.1f}s to {e:.1f}s (duration: {e - s:.1f}s)")

    if window_number is not None:
        if 1 <= window_number <= len(windows):
            print(f"Using window {window_number} (as specified)")
            return windows[window_number - 1]
        else:
            raise ValueError(f"window_number={window_number} out of range - only "
                              f"{len(windows)} windows found in this telemetry file")

    print("No window_number specified - defaulting to the LAST window. "
          "Set WINDOW_NUMBER explicitly if this isn't the video you're using!")
    return windows[-1]


def find_nearest_telemetry(target_elapsed_sec, telemetry_rows):
    return min(telemetry_rows, key=lambda r: abs(r["elapsed_sec"] - target_elapsed_sec))


def main():
    print("Loading telemetry...")
    telemetry_rows = load_telemetry(AIRDATA_CSV)
    print(f"Loaded {len(telemetry_rows)} telemetry rows")

    recording_window = find_video_recording_window(telemetry_rows, window_number=WINDOW_NUMBER)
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

    frame_interval_seconds = video_duration / TARGET_FRAME_COUNT
    print(f"Extracting {TARGET_FRAME_COUNT} frames, evenly spaced "
          f"(~every {frame_interval_seconds:.3f}s)\n")

    metadata_rows = []

    for i in range(TARGET_FRAME_COUNT):
        video_timestamp_sec = i * frame_interval_seconds
        frame_number = int(video_timestamp_sec * video_fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        if not ret:
            break

        filename = f"vo80_frame_{i:03d}.jpg"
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
            print(f"  Saved {filename} ({i+1}/{TARGET_FRAME_COUNT})")

    cap.release()

    with open(OUTPUT_METADATA_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "altitude_m", "heading_deg", "lat", "lon"])
        writer.writeheader()
        writer.writerows(metadata_rows)

    print(f"\nSaved {len(metadata_rows)} frames and metadata to '{OUTPUT_METADATA_CSV}'")
    print("Update METADATA_CSV in combined_flight_loop.py and vo_health_check.py to this filename.")


if __name__ == "__main__":
    main()
