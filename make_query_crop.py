"""
Makes a GUARANTEED-exact crop from reference.png to use as query.png.
This removes any chance of human error from manually screenshotting/cropping -
if THIS still gives scattered matches, we know the problem is in the matching
algorithm/parameters, not the test images.
"""

import cv2

reference_img = cv2.imread("reference.png")

if reference_img is None:
    raise FileNotFoundError("Could not load reference.png - check it's in this folder")

h, w = reference_img.shape[:2]
print(f"Reference image size: {w} x {h}")

# Crop a chunk from roughly the middle of the image (avoids edges).
# Adjust these numbers if you want a different spot/size.
crop_x1 = w // 3
crop_y1 = h // 3
crop_x2 = crop_x1 + (w // 4)   # crop is 1/4 the width of the reference
crop_y2 = crop_y1 + (h // 4)   # crop is 1/4 the height of the reference

query_crop = reference_img[crop_y1:crop_y2, crop_x1:crop_x2]

cv2.imwrite("query.png", query_crop)
print(f"Saved guaranteed-exact crop as query.png")
print(f"Crop location in reference: x={crop_x1}-{crop_x2}, y={crop_y1}-{crop_y2}")
print(f"(Compare this to the 'ESTIMATED LOCATION' the matching script gives you)")
