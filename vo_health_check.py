"""
VO Health Check on Dense Frame Sequence
=============================================================
Checks whether VO's frame-to-frame matching is behaving sensibly on
this specific flight's frames (over dense urban rooftops - a known weak
spot for classical feature matching, per earlier project findings).

Prints matches found and pixel displacement for every consecutive frame
pair - look for suspiciously low match counts, wildly inconsistent
displacement magnitudes, or displacement directions that don't make
sense for what should be a fairly steady flight path.
"""

import cv2
import csv
import math

from visual_odometry import estimate_frame_displacement

METADATA_CSV = "frames_80_metadata.csv"  # or dense_frames_metadata_70.csv


def main():
    with open(METADATA_CSV, "r") as f:
        reader = csv.DictReader(f)
        frames = list(reader)

    print(f"Loaded {len(frames)} frames\n")
    print(f"{'Step':<6}{'Matches':<10}{'dx':<10}{'dy':<10}{'Magnitude':<12}")

    prev_gray = cv2.imread(frames[0]["filename"], cv2.IMREAD_GRAYSCALE)

    magnitudes = []
    match_counts = []

    for i in range(1, len(frames)):
        curr_gray = cv2.imread(frames[i]["filename"], cv2.IMREAD_GRAYSCALE)
        displacement = estimate_frame_displacement(prev_gray, curr_gray)

        if displacement is None:
            print(f"{i:<6}{'FAILED':<10}{'-':<10}{'-':<10}{'-':<12}")
        else:
            mag = math.sqrt(displacement["dx_px"] ** 2 + displacement["dy_px"] ** 2)
            print(f"{i:<6}{displacement['num_matches']:<10}"
                  f"{displacement['dx_px']:<10.1f}{displacement['dy_px']:<10.1f}{mag:<12.1f}")
            magnitudes.append(mag)
            match_counts.append(displacement["num_matches"])

        prev_gray = curr_gray

    if magnitudes:
        print(f"\nDisplacement magnitude - mean: {sum(magnitudes)/len(magnitudes):.1f}, "
              f"min: {min(magnitudes):.1f}, max: {max(magnitudes):.1f}")
        print(f"Match count - mean: {sum(match_counts)/len(match_counts):.0f}, "
              f"min: {min(match_counts)}, max: {max(match_counts)}")
        print(f"\nHighly inconsistent magnitudes (min near 0, max very large) or")
        print(f"low match counts would confirm VO is struggling on this terrain.")


if __name__ == "__main__":
    main()
