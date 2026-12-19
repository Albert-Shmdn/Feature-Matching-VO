"""
test_undistort_photo.py - take a picture through the SAME camera + undistortion path the flight uses.

    python3 test_undistort_photo.py

Saves (in the current folder):
    test_before.jpg      frame from the camera (turned 180 deg like the flight code does), NOT undistorted
    test_after.jpg       the same frame after the lens undistortion
    test_compare.jpg     both side by side, with a grid so you can see if straight lines are straight

Do not run it while shadow_copilot.py or another camera program is running.
"""
import sys
import time

import cv2
import numpy as np

from lens_undistort import load_undistorter
from pi_camera import PiCamera

SIZE = (1920, 1200)

und = load_undistorter()
if und is None:
    sys.exit("No camera_calibration.npz in this folder - run the lens calibration first.")

cam = PiCamera(SIZE, fps=5)
time.sleep(1.5)                      # let exposure settle
for _ in range(5):                   # throw away the first frames
    frame = cam.capture_array()
frame = cam.capture_array()
rot = cam.rotate_180
cam.stop()

after = und.apply(frame, rotated=rot)        # colour frame goes through the same remap as the gray one

cv2.imwrite("test_before.jpg", frame)
cv2.imwrite("test_after.jpg", after)


def grid(img):
    g = img.copy()
    h, w = g.shape[:2]
    for x in range(0, w, 160):
        cv2.line(g, (x, 0), (x, h), (0, 255, 255), 1)
    for y in range(0, h, 160):
        cv2.line(g, (0, y), (w, y), (0, 255, 255), 1)
    return g


half = lambda im: cv2.resize(im, (SIZE[0] // 2, SIZE[1] // 2))
cmp_ = np.hstack([half(grid(frame)), half(grid(after))])
cv2.putText(cmp_, "BEFORE (not undistorted)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
cv2.putText(cmp_, "AFTER (undistorted)", (SIZE[0] // 2 + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
cv2.imwrite("test_compare.jpg", cmp_)
print(f"Frame turned 180 deg: {rot}   lens HFOV after undistortion: {und.hfov_deg:.1f} deg")
print("Saved test_before.jpg, test_after.jpg, test_compare.jpg")
