"""
Pixel-to-GPS Converter
-----------------------------------------------------------
Takes a pixel location (like the one trn_match_test.py estimated)
and converts it into a real-world GPS coordinate (latitude/longitude),
using the known GPS coordinates of the reference image's corners.

This is the bridge between "TRN found a match at pixel (x,y)" and
"TRN says the drone is at this GPS location" - the piece a real
flight controller would actually need.
"""

import cv2

# -------------------------------------------------------------
# STEP 1: Known GPS coordinates of reference.png's corners
# -------------------------------------------------------------
# These came from looking up the corners of your reference image
# in Google Maps/Earth. Replace these with your own if you use a
# different reference image later.

# Top-left corner of reference.png
TOP_LEFT_LAT = 24.796411
TOP_LEFT_LON = 93.952881

# Bottom-right corner of reference.png
BOTTOM_RIGHT_LAT = 24.793214
BOTTOM_RIGHT_LON = 93.963497

# -------------------------------------------------------------
# STEP 2: Get the pixel size of reference.png
# -------------------------------------------------------------
# We need this to know the full width/height in pixels, so we can
# calculate "what fraction across the image is this pixel."

reference_img = cv2.imread("reference.png")
if reference_img is None:
    raise FileNotFoundError("Could not load reference.png - check it's in this folder")

ref_height, ref_width = reference_img.shape[:2]
print(f"Reference image size: {ref_width} x {ref_height} pixels")


# -------------------------------------------------------------
# STEP 3: The conversion function
# -------------------------------------------------------------
def pixel_to_gps(pixel_x, pixel_y):
    """
    Converts a pixel (x, y) location in reference.png into a
    real-world (latitude, longitude) GPS coordinate.

    Uses simple linear interpolation - treats the small image area
    as flat, which is a reasonable approximation for areas this size
    (this would NOT be accurate for huge areas spanning many km,
    but is fine for a local reference map like this).
    """
    # What FRACTION across the image (0.0 to 1.0) is this pixel?
    fraction_x = pixel_x / ref_width   # 0.0 = left edge, 1.0 = right edge
    fraction_y = pixel_y / ref_height  # 0.0 = top edge, 1.0 = bottom edge

    # Apply that same fraction to the GPS coordinate range.
    # Longitude increases left -> right (matches fraction_x directly)
    lon = TOP_LEFT_LON + fraction_x * (BOTTOM_RIGHT_LON - TOP_LEFT_LON)

    # Latitude DECREASES top -> bottom (so we go from top_lat toward bottom_lat)
    lat = TOP_LEFT_LAT + fraction_y * (BOTTOM_RIGHT_LAT - TOP_LEFT_LAT)

    return lat, lon


# -------------------------------------------------------------
# STEP 4: Test it
# -------------------------------------------------------------
if __name__ == "__main__":
    print("\n--- Sanity checks ---")

    # Top-left pixel should return ~ the top-left GPS coordinate
    lat, lon = pixel_to_gps(0, 0)
    print(f"Pixel (0,0) -> GPS ({lat:.6f}, {lon:.6f})  [should match top-left corner]")

    # Bottom-right pixel should return ~ the bottom-right GPS coordinate
    lat, lon = pixel_to_gps(ref_width, ref_height)
    print(f"Pixel ({ref_width},{ref_height}) -> GPS ({lat:.6f}, {lon:.6f})  [should match bottom-right corner]")

    # Center pixel should return roughly the midpoint
    lat, lon = pixel_to_gps(ref_width / 2, ref_height / 2)
    print(f"Pixel (center) -> GPS ({lat:.6f}, {lon:.6f})  [should be roughly the midpoint]")

    print("\n--- Now try YOUR matched pixel location ---")
    print("Enter the x,y pixel values that trn_match_test.py printed as the ESTIMATED LOCATION")

    try:
        x = float(input("Pixel x: "))
        y = float(input("Pixel y: "))
        lat, lon = pixel_to_gps(x, y)
        print(f"\n>>> Estimated GPS location: {lat:.6f}, {lon:.6f}")
        print(">>> Paste these numbers into Google Maps to see where it thinks you are!")
    except ValueError:
        print("(Skipped manual input - no valid numbers entered)")
