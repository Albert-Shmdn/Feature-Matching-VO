"""
Find the Level-Flight Segment
=============================================================
Scans your full flight telemetry CSV and prints altitude over time, so
you can identify exactly when the drone stopped climbing and leveled
off - that's the time range we should use for VO calibration, not the
climb-out phase.
"""

import csv

AIRDATA_CSV = "flight_telemetry.csv"

with open(AIRDATA_CSV, "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    reader.fieldnames = [name.strip() for name in reader.fieldnames]

    print(f"{'Elapsed (s)':<14}{'Datetime (UTC)':<22}{'Altitude (m)':<14}")

    last_printed_sec = -1
    for row in reader:
        try:
            elapsed_sec = float(row["time(millisecond)"]) / 1000
            # Only print roughly once per second, to keep the output readable
            if int(elapsed_sec) != last_printed_sec:
                altitude_m = float(row["altitude(feet)"]) * 0.3048
                print(f"{elapsed_sec:<14.1f}{row['datetime(utc)']:<22}{altitude_m:<14.2f}")
                last_printed_sec = int(elapsed_sec)
        except (ValueError, KeyError):
            continue

print("\nLook for where the Altitude (m) column STOPS increasing and stays roughly")
print("flat/constant - that's when the drone leveled off. Note the 'Datetime (UTC)'")
print("at that point - that's when your NEXT calibration video recording should")
print("start (i.e. start recording only once altitude has plateaued).")
