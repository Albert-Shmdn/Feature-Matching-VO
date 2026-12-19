"""
Find Stationary GPS Stretches - Raw Telemetry Only
=============================================================
Scans the ENTIRE flight telemetry CSV directly (no video alignment
assumptions involved) and reports any stretch where the drone's GPS
position barely changed for several seconds - i.e. where it was
hovering, turning in place, or otherwise not translating.

Times reported are ELAPSED SECONDS SINCE TAKEOFF (motor start), plus
the real UTC datetime - so you can cross-check this against your own
memory of the flight or the video's own timeline, independent of any
guess we made about when the video recording started.
"""

import csv
import math

AIRDATA_CSV = "flight_telemetry.csv"

# A stretch counts as "stationary" if consecutive readings move less than
# this distance (in meters) - tune if needed.
STATIONARY_THRESHOLD_M = 0.05

# Minimum duration (seconds) for a stretch to be worth reporting - avoids
# flagging single-instant noise.
MIN_STATIONARY_DURATION_SEC = 2.0


def haversine_distance_m(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


rows = []
with open(AIRDATA_CSV, "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    reader.fieldnames = [name.strip() for name in reader.fieldnames]
    for row in reader:
        try:
            rows.append({
                "elapsed_sec": float(row["time(millisecond)"]) / 1000,
                "datetime": row["datetime(utc)"],
                "lat": float(row["latitude"]),
                "lon": float(row["longitude"]),
                "heading": row.get("compass_heading(degrees)", "?"),
            })
        except (ValueError, KeyError):
            continue

print(f"Loaded {len(rows)} telemetry rows, scanning for stationary stretches...\n")

stretch_start_idx = None

for i in range(1, len(rows)):
    dist = haversine_distance_m(rows[i - 1]["lat"], rows[i - 1]["lon"], rows[i]["lat"], rows[i]["lon"])

    if dist < STATIONARY_THRESHOLD_M:
        if stretch_start_idx is None:
            stretch_start_idx = i - 1
    else:
        if stretch_start_idx is not None:
            duration = rows[i - 1]["elapsed_sec"] - rows[stretch_start_idx]["elapsed_sec"]
            if duration >= MIN_STATIONARY_DURATION_SEC:
                print(f"STATIONARY from {rows[stretch_start_idx]['elapsed_sec']:.1f}s to "
                      f"{rows[i - 1]['elapsed_sec']:.1f}s after takeoff "
                      f"(duration: {duration:.1f}s)")
                print(f"  UTC: {rows[stretch_start_idx]['datetime']} to {rows[i - 1]['datetime']}")
                print(f"  Heading at start: {rows[stretch_start_idx]['heading']}, "
                      f"at end: {rows[i - 1]['heading']}")
                print()
            stretch_start_idx = None

print("Done. Compare the 'elapsed seconds after takeoff' values above against")
print("your own knowledge of the flight (e.g. a turn you remember making) or")
print("against the video file's own visible timeline, to check for any offset")
print("between our assumed video start time and the real one.")
