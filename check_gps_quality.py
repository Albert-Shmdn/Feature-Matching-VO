"""
Check GPS Quality During the Suspicious Window
=============================================================
Steps 59-77 showed near-zero real GPS movement while pixel displacement
stayed normal - this checks whether satellite count / GPS quality dropped
during that time, which would confirm a GPS glitch rather than the drone
actually slowing down.
"""

import csv
from datetime import datetime

AIRDATA_CSV = "flight_telemetry.csv"
VIDEO_START_UTC = "2026-09-03 06:04:31"   # CONFIRMED via isVideo flag transition

# Steps 59-77 at 0.5s/frame = roughly 29.5s to 38.5s into the video
WINDOW_START_SEC = 25   # a bit of buffer before
WINDOW_END_SEC = 42     # a bit of buffer after

with open(AIRDATA_CSV, "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    reader.fieldnames = [name.strip() for name in reader.fieldnames]

    video_start_dt = datetime.strptime(VIDEO_START_UTC, "%Y-%m-%d %H:%M:%S")

    print(f"{'Elapsed video (s)':<20}{'Datetime (UTC)':<22}{'Satellites':<12}{'GPS Level':<12}{'Heading':<10}{'Lat':<14}{'Lon':<14}")

    for row in reader:
        try:
            dt = datetime.strptime(row["datetime(utc)"], "%Y-%m-%d %H:%M:%S")
            elapsed_video_sec = (dt - video_start_dt).total_seconds()

            if WINDOW_START_SEC <= elapsed_video_sec <= WINDOW_END_SEC:
                print(f"{elapsed_video_sec:<20.1f}{row['datetime(utc)']:<22}"
                      f"{row.get('satellites', '?'):<12}{row.get('gpslevel', '?'):<12}"
                      f"{row.get('compass_heading(degrees)', '?'):<10}"
                      f"{row['latitude']:<14}{row['longitude']:<14}")
        except (ValueError, KeyError):
            continue
