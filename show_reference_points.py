"""
show_reference_points.py - see the AKAZE reference points on the map, with GPS coordinates
==========================================================================================
Reads satellite_reference_index.pkl (made by build_reference_index.py) and picks a SMALL
set of points (default 20) spread evenly over the map, so they are easy to check by eye
and to plot on a real map. Writes:

    reference_points.png   the map with each point circled and labelled "number: latitude, longitude"
    reference_points.csv   number, latitude, longitude, pixel x/y, Google Maps link
    reference_points.kml   open in Google Earth, or import into Google My Maps
    reference_all_points.png  (only with --all) every feature as a tiny dot, for a quick overview

    python3 show_reference_points.py            # 20 points
    python3 show_reference_points.py --n 30
    python3 show_reference_points.py --all

To check the map is placed correctly: look at the numbered points on the picture, find the
same spot in Google Maps / Earth using the latitude/longitude, and see if they agree.

NOTE: this only chooses points to LOOK AT. The real index keeps all its features
(thousands); the satellite matching needs them, so do not cut the index down to 20.
"""
import argparse
import csv
import pickle

import cv2
import numpy as np


def spread_points(pixels, n, valid=None):
    """n points spread evenly over the map (farthest-point sampling)."""
    p = np.asarray(pixels, dtype=np.float64)
    idx_all = np.arange(len(p))
    if valid is not None:
        idx_all = idx_all[valid]
        p = p[idx_all]
    if len(p) <= n:
        return idx_all
    centre = p.mean(axis=0)
    chosen = [int(np.argmin(((p - centre) ** 2).sum(axis=1)))]
    dist = ((p - p[chosen[0]]) ** 2).sum(axis=1)
    for _ in range(n - 1):
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, ((p - p[nxt]) ** 2).sum(axis=1))
    return idx_all[chosen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--index", default="satellite_reference_index.pkl")
    ap.add_argument("--image", default="reference.png")
    ap.add_argument("--mask", default="reference_mask.png")
    ap.add_argument("--all", action="store_true", help="also draw every feature as a tiny dot")
    a = ap.parse_args()

    with open(a.index, "rb") as f:
        index = pickle.load(f)
    pix = np.asarray(index["keypoint_pixels"], dtype=np.float64)
    gps = np.asarray(index["keypoint_gps"], dtype=np.float64)
    print(f"Index has {len(pix)} features; map {index['ref_width']} x {index['ref_height']} px, "
          f"{index['reference_gsd']:.4f} m/px")

    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"Could not read {a.image}")
    if img.shape[1] != index["ref_width"] or img.shape[0] != index["ref_height"]:
        print(f"WARNING: {a.image} is {img.shape[1]} x {img.shape[0]} but the index was built for "
              f"{index['ref_width']} x {index['ref_height']} - the points will not line up.")

    valid = None
    mask = cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE)
    if mask is not None and mask.shape == img.shape[:2]:
        xs = np.clip(pix[:, 0].astype(int), 0, mask.shape[1] - 1)
        ys = np.clip(pix[:, 1].astype(int), 0, mask.shape[0] - 1)
        valid = mask[ys, xs] > 0
        print(f"{int(valid.sum())} of {len(pix)} features are inside the real photo area")

    chosen = spread_points(pix, a.n, valid)
    shrink = min(1.0, 2000.0 / img.shape[1])
    view = cv2.resize(img, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)

    if a.all:
        allv = view.copy()
        for x, y in pix:
            cv2.circle(allv, (int(x * shrink), int(y * shrink)), 1, (0, 255, 255), -1)
        cv2.imwrite("reference_all_points.png", allv)
        print("Wrote reference_all_points.png")

    rows = []
    for k, i in enumerate(chosen, start=1):
        x, y = pix[i]
        lat, lon = gps[i]
        cx, cy = int(x * shrink), int(y * shrink)
        cv2.circle(view, (cx, cy), 9, (0, 0, 255), 2)
        cv2.circle(view, (cx, cy), 2, (0, 0, 255), -1)
        label = f"{k}: {lat:.6f}, {lon:.6f}"
        scale_t, thick = 0.6, 2
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale_t, thick)
        # put the label to the right of the point, or to the left near the right edge,
        # and below the point near the top edge
        lx = cx + 14 if cx + 14 + tw + 6 < view.shape[1] else cx - 14 - tw - 6
        ly = cy - 8 if cy - th - 12 > 0 else cy + th + 14
        cv2.rectangle(view, (lx - 3, ly - th - 4), (lx + tw + 3, ly + base + 2), (255, 255, 255), -1)
        cv2.putText(view, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, scale_t, (0, 0, 200), thick)
        rows.append((k, lat, lon, x, y))

    cv2.imwrite("reference_points.png", view)

    with open("reference_points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point", "latitude", "longitude", "pixel_x", "pixel_y", "google_maps"])
        for k, lat, lon, x, y in rows:
            w.writerow([k, f"{lat:.7f}", f"{lon:.7f}", f"{x:.0f}", f"{y:.0f}",
                        f"https://www.google.com/maps?q={lat:.7f},{lon:.7f}&t=k"])

    with open("reference_points.kml", "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2">'
                '<Document><name>AKAZE reference points</name>\n')
        for k, lat, lon, x, y in rows:
            f.write(f"<Placemark><name>{k}</name><description>pixel {x:.0f}, {y:.0f}</description>"
                    f"<Point><coordinates>{lon:.7f},{lat:.7f},0</coordinates></Point></Placemark>\n")
        f.write("</Document></kml>\n")

    print(f"\n{'#':>3}  {'latitude':>11}  {'longitude':>11}   pixel")
    for k, lat, lon, x, y in rows:
        print(f"{k:>3}  {lat:11.6f}  {lon:11.6f}   ({x:.0f}, {y:.0f})")
    print("\nWrote reference_points.png, reference_points.csv, reference_points.kml")


if __name__ == "__main__":
    main()
