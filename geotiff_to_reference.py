"""
geotiff_to_reference.py - turn a downloaded GeoTIFF map into reference.png + its corners
=======================================================================================
For a map you downloaded (e.g. SAS.Planet -> GeoTIFF). It writes the same three files
that georeference_photo.py writes, so the next step is the same:

    python3 geotiff_to_reference.py reference.tif
    python3 build_reference_index.py        (answer y to use the saved corners)

Writes reference.png, reference_corners.txt (exact OUTER corners of the picture, from the
file's own georeferencing) and removes any old reference_mask.png (a downloaded map has no
black rotated corners, and a leftover mask from another map would hide real features).
Needs rasterio (pip install rasterio, inside the venv).

Export tip: in SAS.Planet choose the projection "Geographic (WGS 84)" when you stitch.
"""
import math
import os
import sys

import cv2
import numpy as np

try:
    import rasterio
    from rasterio.warp import transform_bounds
except ImportError:
    sys.exit("rasterio is missing. Inside the venv run:  pip install rasterio")

src = sys.argv[1] if len(sys.argv) > 1 else "reference.tif"
with rasterio.open(src) as ds:
    w, h = ds.width, ds.height
    print(f"{src}: {w} x {h} px, {ds.count} bands, CRS {ds.crs}")
    if ds.crs is None:
        sys.exit("This file has no georeferencing (no CRS). It needs a GeoTIFF with coordinates.")
    left, bottom, right, top = ds.bounds                  # outer edges of the picture
    if not ds.crs.is_geographic:
        print("NOTE: the map is not in latitude/longitude (probably Web Mercator). Over an area of "
              "a few km the difference is well under a metre, so it is used as it is.")
        left, bottom, right, top = transform_bounds(ds.crs, "EPSG:4326", left, bottom, right, top)
    bands = min(ds.count, 3)
    data = ds.read(list(range(1, bands + 1)))
    if data.dtype != np.uint8:
        data = np.clip(data.astype(np.float64) / max(1.0, float(data.max())) * 255.0, 0, 255).astype(np.uint8)
    if bands == 1:
        img = data[0]
    else:
        img = np.dstack([data[2], data[1], data[0]]) if bands == 3 else data[0]   # RGB -> BGR

tl_lat, tl_lon, br_lat, br_lon = top, left, bottom, right
cv2.imwrite("reference.png", img)
with open("reference_corners.txt", "w") as f:
    f.write(f"{tl_lat:.8f}\n{tl_lon:.8f}\n{br_lat:.8f}\n{br_lon:.8f}\n")
if os.path.exists("reference_mask.png"):
    os.remove("reference_mask.png")
    print("Removed the old reference_mask.png")

mid = math.radians((tl_lat + br_lat) / 2)
width_m = math.radians(br_lon - tl_lon) * 6371000 * math.cos(mid)
height_m = math.radians(tl_lat - br_lat) * 6371000
print(f"Wrote reference.png and reference_corners.txt")
print(f"  Top-left:     {tl_lat:.6f}, {tl_lon:.6f}")
print(f"  Bottom-right: {br_lat:.6f}, {br_lon:.6f}")
print(f"  Ground size {width_m:.0f} m x {height_m:.0f} m, {width_m / w:.3f} m/px across, "
      f"{height_m / h:.3f} m/px down (the two should be nearly equal)")
