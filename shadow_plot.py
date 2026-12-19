"""
shadow_plot.py - the real GPS path and the Pi's paths drawn ON your reference map
=================================================================================
    python3 shadow_plot.py                              # newest run in shadow_logs/
    python3 shadow_plot.py shadow_logs/run_20261204_160000
    python3 shadow_plot.py shadow_logs/run_... --map reference.png --corners reference_corners.txt

Writes into the run folder:
  shadow_map.png    the reference map with
                      white  = the real GPS path (the truth)
                      red    = visual odometry only
                      blue   = visual odometry + satellite correction
                      green  = each satellite fix (dot), joined to where the GPS really was
                    start marker, end markers, and the final error written on the picture
  shadow_plot.png   error against the real GPS over time (needs matplotlib; skipped if missing)

If the map or corners file is missing, the paths are drawn on a plain grid in metres.
"""
import csv
import glob
import math
import os
import sys

import cv2
import numpy as np

GPS_C, VO_C, FUSED_C, FIX_C = (255, 255, 255), (60, 60, 255), (255, 150, 30), (60, 220, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def arg_value(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def text(img, s, org, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def polyline(img, pts, color, width):
    if len(pts) < 2:
        return
    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [arr], False, (0, 0, 0), width + 3, cv2.LINE_AA)
    cv2.polylines(img, [arr], False, color, width, cv2.LINE_AA)


def nice_length(m):
    for v in (10, 20, 50, 100, 200, 500, 1000, 2000):
        if v >= m:
            return v
    return 5000


def main():
    skip = {arg_value("--map", None), arg_value("--corners", None)}
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in skip]
    if args:
        run = args[0].rstrip("/")
    else:
        runs = sorted(glob.glob("shadow_logs/run_*"))
        if not runs:
            sys.exit("No runs found in shadow_logs/")
        run = runs[-1]
    rows = read_csv(os.path.join(run, "track.csv"))
    if len(rows) < 2:
        sys.exit("track.csv has too few rows")
    fixes = []
    n_rejected = 0
    fp = os.path.join(run, "satellite_fixes.csv")
    if os.path.exists(fp):
        allfix = read_csv(fp)
        fixes = [f for f in allfix if f.get("accepted", "1") in ("1", "")]       # used fixes only
        n_rejected = len(allfix) - len(fixes)

    map_path = arg_value("--map", "reference.png")
    cor_path = arg_value("--corners", "reference_corners.txt")
    ref = cv2.imread(map_path) if os.path.exists(map_path) else None
    have_map = ref is not None and os.path.exists(cor_path)
    lat0, lon0 = float(rows[0]["gps_lat"]), float(rows[0]["gps_lon"])

    if have_map:
        tl_lat, tl_lon, br_lat, br_lon = [float(x) for x in open(cor_path).read().split()[:4]]
        H, W = ref.shape[:2]
        mid = math.radians((tl_lat + br_lat) / 2)
        gsd = math.radians(br_lon - tl_lon) * 6371000 * math.cos(mid) / W      # metres per map pixel

        def to_px(lat, lon):
            return ((float(lon) - tl_lon) / (br_lon - tl_lon) * W,
                    (float(lat) - tl_lat) / (br_lat - tl_lat) * H)
    else:
        print("No reference map / corners found - drawing on a plain grid.")
        gsd = 0.5
        kx = 111320.0 * math.cos(math.radians(lat0))

        def to_px(lat, lon):
            return ((float(lon) - lon0) * kx / gsd + 2000, -(float(lat) - lat0) * 111320.0 / gsd + 2000)

    tracks = {
        "gps": [to_px(r["gps_lat"], r["gps_lon"]) for r in rows],
        "vo": [to_px(r["vo_lat"], r["vo_lon"]) for r in rows],
        "fused": [to_px(r["fused_lat"], r["fused_lon"]) for r in rows],
    }
    fix_pts = [(to_px(f["sat_lat"], f["sat_lon"]), to_px(f["gps_lat"], f["gps_lon"])) for f in fixes]

    allx = [p[0] for t in tracks.values() for p in t] + [p[0] for a, b in fix_pts for p in (a, b)]
    ally = [p[1] for t in tracks.values() for p in t] + [p[1] for a, b in fix_pts for p in (a, b)]
    margin = 150.0 / gsd
    x0, x1 = int(min(allx) - margin), int(max(allx) + margin)
    y0, y1 = int(min(ally) - margin), int(max(ally) + margin)
    if have_map:
        # the flight may leave the map: keep the whole track and show the part without
        # map as dark grey
        crop = np.full((y1 - y0, x1 - x0, 3), 45, np.uint8)
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if sx1 > sx0 and sy1 > sy0:
            patch = ref[sy0:sy1, sx0:sx1]
            if patch.ndim == 2:
                patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
            crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = patch
        else:
            print("WARNING: the tracks are completely outside the map.")
    else:
        crop = np.full((y1 - y0, x1 - x0, 3), 60, np.uint8)
        step = max(1, int(100.0 / gsd))
        for gx in range(0, crop.shape[1], step):
            cv2.line(crop, (gx, 0), (gx, crop.shape[0]), (90, 90, 90), 1)
        for gy in range(0, crop.shape[0], step):
            cv2.line(crop, (0, gy), (crop.shape[1], gy), (90, 90, 90), 1)
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)

    shrink = min(1.0, 1800.0 / max(crop.shape[:2]))
    img = cv2.resize(crop, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    img = cv2.addWeighted(img, 0.75, np.zeros_like(img), 0.25, 0)   # dim the map a little

    def tp(p):
        return (int((p[0] - x0) * shrink), int((p[1] - y0) * shrink))

    gps_p = [tp(p) for p in tracks["gps"]]
    vo_p = [tp(p) for p in tracks["vo"]]
    fu_p = [tp(p) for p in tracks["fused"]]

    for a, b in fix_pts:
        pa, pb = tp(a), tp(b)
        cv2.line(img, pa, pb, FIX_C, 1, cv2.LINE_AA)
        cv2.circle(img, pa, 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, pa, 3, FIX_C, -1, cv2.LINE_AA)
    polyline(img, vo_p, VO_C, 3)
    polyline(img, fu_p, FUSED_C, 3)
    polyline(img, gps_p, GPS_C, 4)

    cv2.circle(img, gps_p[0], 11, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, gps_p[0], 8, (80, 220, 80), -1, cv2.LINE_AA)
    text(img, "start", (gps_p[0][0] + 14, gps_p[0][1] - 10), 0.7)
    for pts, color in ((vo_p, VO_C), (fu_p, FUSED_C)):
        cv2.line(img, pts[-1], gps_p[-1], color, 1, cv2.LINE_AA)
        cv2.circle(img, pts[-1], 8, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, pts[-1], 6, color, -1, cv2.LINE_AA)
    cv2.circle(img, gps_p[-1], 9, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, gps_p[-1], 6, GPS_C, -1, cv2.LINE_AA)
    text(img, "end", (gps_p[-1][0] + 14, gps_p[-1][1] + 18), 0.7)

    last = rows[-1]
    dist = float(last["gps_dist_m"])
    e_vo, e_fu = float(last["err_vo_m"]), float(last["err_fused_m"])

    def pct(e):
        return f"{100 * e / dist:.1f}%" if dist > 0 else "-"

    items = [("real GPS path", GPS_C),
             (f"VO only: final error {e_vo:.0f} m ({pct(e_vo)} of {dist:.0f} m)", VO_C),
             (f"VO + satellite: final error {e_fu:.0f} m ({pct(e_fu)})", FUSED_C)]
    if fixes:
        items.append((f"satellite fixes used ({len(fixes)}), rejected ({n_rejected})", FIX_C))
    bw = 620
    cv2.rectangle(img, (10, 10), (10 + bw, 20 + 34 * len(items)), (0, 0, 0), -1)
    cv2.rectangle(img, (10, 10), (10 + bw, 20 + 34 * len(items)), (200, 200, 200), 1)
    for i, (label, color) in enumerate(items):
        y = 38 + 34 * i
        cv2.line(img, (24, y - 6), (70, y - 6), color, 4, cv2.LINE_AA)
        cv2.putText(img, label, (82, y), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    px_per_m = shrink / gsd
    bar_m = nice_length(img.shape[1] * 0.18 / px_per_m)
    bar_px = int(bar_m * px_per_m)
    by = img.shape[0] - 30
    cv2.line(img, (20, by), (20 + bar_px, by), (0, 0, 0), 8, cv2.LINE_AA)
    cv2.line(img, (20, by), (20 + bar_px, by), (255, 255, 255), 4, cv2.LINE_AA)
    text(img, f"{bar_m} m", (20, by - 12), 0.7)
    if have_map:
        cx, cy = img.shape[1] - 50, 70
        cv2.arrowedLine(img, (cx, cy + 40), (cx, cy), (0, 0, 0), 7, cv2.LINE_AA, tipLength=0.35)
        cv2.arrowedLine(img, (cx, cy + 40), (cx, cy), (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.35)
        text(img, "N", (cx - 9, cy - 10), 0.8)

    out = os.path.join(run, "shadow_map.png")
    cv2.imwrite(out, img)
    print(f"Saved {out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipped the error graph (sudo apt install python3-matplotlib)")
        return
    t = [float(r["t_s"]) for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, [float(r["err_vo_m"]) for r in rows], color="#d62728", label="VO only")
    ax.plot(t, [float(r["err_fused_m"]) for r in rows], color="#1f77b4", label="VO + satellite")
    if fixes:
        ax.plot([float(x["t_s"]) for x in fixes], [float(x["err_m"]) for x in fixes],
                "o", color="#2ca02c", ms=4, label="each satellite fix vs GPS")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("distance from real GPS (m)")
    ax.set_title("Error against the real GPS")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out2 = os.path.join(run, "shadow_plot.png")
    fig.savefig(out2, dpi=130)
    print(f"Saved {out2}")


if __name__ == "__main__":
    main()
