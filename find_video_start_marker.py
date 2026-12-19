"""
Find Exact Video Start Time from isVideo Flag
=============================================================
The airdata.com CSV includes an 'isVideo' column that flips from 0 to 1
at the exact moment video recording started - this is ground truth from
the flight controller itself, more precise than file metadata or memory.
"""

import csv

AIRDATA_CSV = "flight_telemetry.csv"

with open(AIRDATA_CSV, "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    reader.fieldnames = [name.strip() for name in reader.fieldnames]

    prev_is_video = None
    transitions = []

    for row in reader:
        try:
            is_video = row.get("isVideo", "").strip()
            elapsed_sec = float(row["time(millisecond)"]) / 1000

            if prev_is_video is not None and is_video != prev_is_video:
                transitions.append({
                    "elapsed_sec": elapsed_sec,
                    "datetime": row["datetime(utc)"],
                    "change": f"{prev_is_video} -> {is_video}",
                })

            prev_is_video = is_video
        except (ValueError, KeyError):
            continue

if transitions:
    print("isVideo flag transitions found:\n")
    for t in transitions:
        print(f"  At {t['elapsed_sec']:.1f}s after takeoff ({t['datetime']} UTC): {t['change']}")
    print("\nA transition from '0 -> 1' marks the moment recording STARTED.")
    print("A transition from '1 -> 0' marks the moment recording STOPPED.")
else:
    print("No isVideo transitions found - the column may not be populated in this export,")
    print("or recording state wasn't logged. Check the column exists with real 0/1 values")
    print("(some airdata.com exports only populate this with a paid tier).")
