"""
Calibrate Camera Mounting Rotation Offset
=============================================================
Finds the exact CAMERA_MOUNTING_ROTATION_OFFSET_DEG value by comparing,
for every frame pair:
  - The REAL bearing (compass direction) the drone actually traveled,
    calculated from real GPS positions
  - VO's RAW estimated bearing, calculated from pixel displacement +
    heading, using a ZERO offset (uncorrected)

The constant difference between these two (averaged across many steps,
using circular/vector averaging so it handles wraparound correctly)
IS the rotation offset needed - same rigorous approach used to find
SCALE_CORRECTION_FACTOR, applied to rotation instead of scale.
"""

import cv2
import csv
import math

from visual_odometry import estimate_frame_displacement

METADATA_CSV = "frames_80_metadata.csv"

# Set to True to test the "coordinate handedness/mirror" hypothesis instead
# of a pure rotation offset - if TRUE gives a MORE consistent needed_offset
# across different flights/headings than FALSE does, that confirms the real
# bug is a flip, not a twist.
TEST_Y_FLIP = True


def haversine_bearing_deg(lat1, lon1, lat2, lon2):
    """Real-world compass bearing (0=North, 90=East) from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_lambda = math.radians(lon2 - lon1)
    x = math.sin(d_lambda) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(d_lambda)
    bearing = math.degrees(math.atan2(x, y))
    return bearing % 360


def vo_raw_bearing_deg(dx_px, dy_px, heading_deg, flip_y=False):
    """VO's estimated bearing using the pixel displacement + heading, with
    ZERO mounting offset applied - this is what we're comparing against
    the real bearing to find the needed correction.

    flip_y: if True, tests the hypothesis that this is a coordinate
    handedness/mirror bug (not a pure rotation) - a real rotation-only
    offset should work identically regardless of flight heading; if the
    needed offset changes between flights, that's the signature of a
    flip, not a twist.
    """
    yaw_rad = math.radians(heading_deg)
    if flip_y:
        dy_px = -dy_px
    d_east = dx_px * math.cos(yaw_rad) - dy_px * math.sin(yaw_rad)
    d_north = dx_px * math.sin(yaw_rad) + dy_px * math.cos(yaw_rad)
    bearing = math.degrees(math.atan2(d_east, d_north))
    return bearing % 360


def main():
    with open(METADATA_CSV, "r") as f:
        reader = csv.DictReader(f)
        frames = list(reader)

    print(f"Loaded {len(frames)} frames\n")

    prev_gray = cv2.imread(frames[0]["filename"], cv2.IMREAD_GRAYSCALE)

    offset_vectors = []  # for circular averaging

    for i in range(1, len(frames)):
        curr_gray = cv2.imread(frames[i]["filename"], cv2.IMREAD_GRAYSCALE)
        displacement = estimate_frame_displacement(prev_gray, curr_gray)

        real_lat1, real_lon1 = float(frames[i - 1]["lat"]), float(frames[i - 1]["lon"])
        real_lat2, real_lon2 = float(frames[i]["lat"]), float(frames[i]["lon"])
        real_dist = math.sqrt((real_lat2 - real_lat1) ** 2 + (real_lon2 - real_lon1) ** 2)

        MIN_REAL_MOVEMENT_DEG = 0.00002  # roughly 2m - skip near-zero movement steps
        if real_dist < MIN_REAL_MOVEMENT_DEG or displacement is None:
            prev_gray = curr_gray
            continue

        real_bearing = haversine_bearing_deg(real_lat1, real_lon1, real_lat2, real_lon2)
        heading = float(frames[i]["heading_deg"])
        vo_bearing = vo_raw_bearing_deg(displacement["dx_px"], displacement["dy_px"], heading, flip_y=TEST_Y_FLIP)

        needed_offset = (real_bearing - vo_bearing) % 360

        offset_vectors.append((math.cos(math.radians(needed_offset)),
                                math.sin(math.radians(needed_offset))))

        print(f"Step {i}: real_bearing={real_bearing:.1f}, vo_bearing={vo_bearing:.1f}, "
              f"needed_offset={needed_offset:.1f}")

        prev_gray = curr_gray

    if offset_vectors:
        avg_x = sum(v[0] for v in offset_vectors) / len(offset_vectors)
        avg_y = sum(v[1] for v in offset_vectors) / len(offset_vectors)
        avg_offset = math.degrees(math.atan2(avg_y, avg_x)) % 360

        if avg_offset > 180:
            avg_offset -= 360

        print(f"\n=== RECOMMENDED CAMERA_MOUNTING_ROTATION_OFFSET_DEG: {avg_offset:.1f} ===")
        print(f"(calculated from {len(offset_vectors)} usable steps)")
        print(f"\nUpdate this value in visual_odometry.py")
    else:
        print("\nNo usable steps found (all had too little real movement, or VO failed).")


if __name__ == "__main__":
    main()
