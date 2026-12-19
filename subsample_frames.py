"""
Subsample Frame Sequence
=============================================================
Reduces an existing frame metadata CSV (e.g. 140 frames) down to a
smaller, evenly-spaced set (e.g. 70 frames), without re-extracting from
the video - just picks which existing frames to use.

Doubling the interval (140 -> 70) roughly HALVES the overlap between
consecutive frames used for VO, which will speed up the combined loop
(fewer VO + satellite correction steps) but may make frame-to-frame VO
matching somewhat less reliable, since there's more change between each
pair of frames. Worth testing whether accuracy holds up acceptably.
"""

import csv

INPUT_METADATA_CSV = "dense_frames_metadata.csv"
OUTPUT_METADATA_CSV = "dense_frames_metadata_70.csv"
TARGET_FRAME_COUNT = 70


def main():
    with open(INPUT_METADATA_CSV, "r") as f:
        reader = csv.DictReader(f)
        all_rows = list(reader)

    print(f"Loaded {len(all_rows)} frames from {INPUT_METADATA_CSV}")

    if TARGET_FRAME_COUNT >= len(all_rows):
        print(f"Target ({TARGET_FRAME_COUNT}) is >= available frames ({len(all_rows)}) - nothing to reduce.")
        selected_rows = all_rows
    else:
        # Pick evenly-spaced indices across the full sequence
        stride = len(all_rows) / TARGET_FRAME_COUNT
        selected_indices = [int(i * stride) for i in range(TARGET_FRAME_COUNT)]
        selected_rows = [all_rows[i] for i in selected_indices]

    with open(OUTPUT_METADATA_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(selected_rows)

    print(f"Saved {len(selected_rows)} evenly-spaced frames to '{OUTPUT_METADATA_CSV}'")
    print(f"Update METADATA_CSV in combined_flight_loop.py to '{OUTPUT_METADATA_CSV}' to use this reduced set.")


if __name__ == "__main__":
    main()
