"""
georeference_photo.py - turn ONE straight-down drone photo into a reference map
================================================================================
build_reference_index.py needs a NORTH-UP image plus the GPS of its top-left and
bottom-right corners. A drone photo is not north-up and has no corners, so this script:
  1. reads the photo's GPS position, height and yaw (DJI stores them inside the JPG),
  2. rotates the photo so north is up,
  3. works out the ground size of one pixel from the height and the camera's field of view,
  4. writes   reference.png            (north-up, grey)
              reference_mask.png       (white where there is real photo, black in the corners)
              reference_corners.txt    (top-left lat, lon, bottom-right lat, lon)
  then run   python3 build_reference_index.py   and answer  y  to use the saved corners.

    python3 georeference_photo.py DJI_0123.JPG --agl 500
Options (use them when the photo does not carry the data, or to correct it):
    --agl  500        true height ABOVE THE GROUND in metres (see warning below)
    --yaw  123.4      camera heading, degrees clockwise from north
    --lat 24.79 --lon 93.95   photo centre, if missing
    --hfov 77.3       horizontal field of view in degrees (default: the Air 2S value in gps_denied_core.py)
    --out-prefix NAME writes NAME.png etc. instead of reference.*

Be aware of the accuracy, because everything the system later reports is relative to this map:
  * height above ground: DJI's RelativeAltitude is height above the TAKE-OFF point, not the
    ground under the photo. Give --agl if they differ. A 1% height error = 1% scale error
    (about 8 m across an 800 m wide photo).
  * yaw: a 2 degree error moves the map edges by about 14 m, and it is NOT a constant offset,
    so the later bias calibration cannot remove it fully.
  * GPS: a few metres, a constant offset the bias calibration can remove.
  * the photo must be straight down (gimbal pitch about -90). A tilted photo gives a distorted map.
A GeoTIFF exported from SAS.Planet is usually more accurate; use this for a quick start.
"""

import argparse
import math
import os
import re
import sys

import cv2
import numpy as np

try:
    import gps_denied_core as core
    DEFAULT_HFOV = core.AIR2S_HORIZONTAL_FOV_DEG
except Exception:                                   # noqa: BLE001
    DEFAULT_HFOV = 77.3


def read_xmp(path):
    """DJI tags from the XMP block at the start of the JPG (no extra libraries needed)."""
    with open(path, "rb") as f:
        head = f.read(400000).decode("latin-1", errors="ignore")
    tags = {}
    for m in re.finditer(r'drone-dji:(\w+)\s*=\s*"([^"]*)"', head):
        tags[m.group(1)] = m.group(2)
    for m in re.finditer(r'<drone-dji:(\w+)>([^<]*)</drone-dji:\1>', head):
        tags.setdefault(m.group(1), m.group(2))
    return tags


def num(tags, *names):
    for n in names:
        if n in tags:
            try:
                return float(tags[n])
            except ValueError:
                pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--agl", type=float)
    ap.add_argument("--yaw", type=float)
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--hfov", type=float, default=DEFAULT_HFOV)
    ap.add_argument("--out-prefix", default="reference")
    a = ap.parse_args()

    img = cv2.imread(a.photo, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Could not read {a.photo}")
    h, w = img.shape
    tags = read_xmp(a.photo)
    print(f"Photo {a.photo}: {w} x {h} px, {len(tags)} DJI tags found")

    lat = a.lat if a.lat is not None else num(tags, "GpsLatitude", "GpsLatitude")
    lon = a.lon if a.lon is not None else num(tags, "GpsLongitude", "GpsLongtitude")
    rel = num(tags, "RelativeAltitude")
    agl = a.agl if a.agl is not None else rel
    yaw = a.yaw if a.yaw is not None else num(tags, "GimbalYawDegree", "FlightYawDegree")
    pitch = num(tags, "GimbalPitchDegree")

    missing = [n for n, v in (("--lat", lat), ("--lon", lon), ("--agl", agl), ("--yaw", yaw)) if v is None]
    if missing:
        sys.exit("The photo does not carry: " + ", ".join(missing) +
                 ". Give them on the command line.")
    if a.agl is None:
        print(f"WARNING: using RelativeAltitude {rel:.1f} m (height above TAKE-OFF) as height above "
              f"the ground. If the ground under the photo is at a different level, pass --agl.")
    if pitch is not None and abs(pitch + 90) > 5:
        print(f"WARNING: gimbal pitch is {pitch:.1f} deg, not -90. The photo is tilted, so the map "
              f"will be distorted. Use a straight-down photo.")

    width_m = 2.0 * agl * math.tan(math.radians(a.hfov) / 2.0)
    gsd = width_m / w
    print(f"Centre {lat:.6f}, {lon:.6f}   height {agl:.1f} m   yaw {yaw:.1f} deg   HFOV {a.hfov:.1f} deg")
    print(f"Ground size of the photo: {width_m:.0f} m x {gsd * h:.0f} m   ({gsd:.4f} m/pixel)")

    # rotate so north is up: the photo's 'up' points at azimuth 'yaw' (clockwise from north),
    # so turn the image CLOCKWISE by yaw (cv2: positive angle = counter-clockwise, hence -yaw)
    ang = math.radians(yaw)
    new_w = int(math.ceil(w * abs(math.cos(ang)) + h * abs(math.sin(ang))))
    new_h = int(math.ceil(w * abs(math.sin(ang)) + h * abs(math.cos(ang))))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -yaw, 1.0)
    M[0, 2] += new_w / 2.0 - w / 2.0
    M[1, 2] += new_h / 2.0 - h / 2.0
    north_up = cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (new_w, new_h),
                          flags=cv2.INTER_NEAREST, borderValue=0)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))          # keep away from the rotated edge

    # the canvas centre is the photo centre
    half_n = (new_h / 2.0) * gsd
    half_e = (new_w / 2.0) * gsd
    tl_lat = lat + half_n / 111320.0
    tl_lon = lon - half_e / (111320.0 * math.cos(math.radians(lat)))
    br_lat = lat - half_n / 111320.0
    br_lon = lon + half_e / (111320.0 * math.cos(math.radians(lat)))

    p = a.out_prefix
    cv2.imwrite(p + ".png", north_up)
    cv2.imwrite(p + "_mask.png", mask)
    with open(p + "_corners.txt", "w") as f:
        f.write(f"{tl_lat:.8f}\n{tl_lon:.8f}\n{br_lat:.8f}\n{br_lon:.8f}\n")

    print(f"\nWrote {p}.png ({new_w} x {new_h}), {p}_mask.png, {p}_corners.txt")
    print(f"  Top-left:     {tl_lat:.6f}, {tl_lon:.6f}")
    print(f"  Bottom-right: {br_lat:.6f}, {br_lon:.6f}")
    if new_w * new_h > 40e6:
        print("NOTE: the map is large; the feature step on the Pi may take several minutes.")
    print("\nNext:  python3 build_reference_index.py   (answer y to use the saved corners)")


if __name__ == "__main__":
    main()
