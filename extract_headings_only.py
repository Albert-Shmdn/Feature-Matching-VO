"""
Extract Heading-Only File from Airdata CSV
=============================================================
Pulls ONLY the compass heading for each frame from your airdata.com
telemetry CSV, producing the lightweight headings.txt format used by
gps_denied_flight_replica.py.

This does NOT extract GPS/lat/lon - just heading, since that's genuinely
equivalent to what a live compass would give you during a real flight
(unlike GPS position, which the whole point of this project is to
operate without). Using the CSV here is just a convenient stand-in for
"I noted the compass heading a few times during flight," nothing more.
"""

import csv

AIRDATA_CSV = "flight_telemetry.csv"
OUTPUT_HEADINGS_FILE = "headings.txt"

# Which recording (1-based, chronological order) to use - MUST match
# WINDOW_NUMBER in extract_80_frames.py, or headings won't correspond to
# the actual frames you extracted.
WINDOW_NUMBER = 1

# Same frame-naming pattern as extract_80_frames.py - must match your
# actual extracted frame filenames
FRAME_NAME_PATTERN = "vo80_frame_{:03d}.jpg"
NUM_FRAMES = 80


def load_telemetry(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for row in reader:
            try:
                rows.append({
                    "elapsed_sec": float(row["time(millisecond)"]) / 1000,
                    "heading_deg": float(row["gimbal_heading(degrees)"]),  # MUST match
                                       # what extract_80_frames.py used for calibration -
                                       # using compass_heading instead introduced a small
                                       # but consistent bias, causing the path to veer.
                    "is_video": row.get("isVideo", "").strip(),
                })
            except (ValueError, KeyError):
                continue
    return rows


def find_video_recording_window(telemetry_rows, window_number=None):
    """Same bug fix as extract_80_frames.py - previously always returned the
    LAST window, silently wrong whenever you're not using the final video
    of a multi-video flight. Now supports explicit window selection."""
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
                              f"{len(windows)} windows found")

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
    print(f"Recording window: {telemetry_start_sec:.1f}s to {telemetry_end_sec:.1f}s "
          f"(duration: {telemetry_duration:.1f}s)\n")

    with open(OUTPUT_HEADINGS_FILE, "w") as out_f:
        for i in range(NUM_FRAMES):
            fraction = (i + 0.5) / NUM_FRAMES
            target_elapsed = telemetry_start_sec + fraction * telemetry_duration
            telemetry = find_nearest_telemetry(target_elapsed, telemetry_rows)

            filename = FRAME_NAME_PATTERN.format(i)
            out_f.write(f"{filename},{telemetry['heading_deg']:.1f}\n")

    print(f"Saved {NUM_FRAMES} headings to '{OUTPUT_HEADINGS_FILE}'")
    print("This file contains ONLY heading (compass direction) - no GPS position at all.")


if __name__ == "__main__":
    main()
