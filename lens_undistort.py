"""
lens_undistort.py - removes the lens distortion measured by lens_calibrate.py.

    und = load_undistorter()          # None if camera_calibration.npz is missing
    gray_fixed = und.apply(gray)      # same size, straight lines are straight
    und.hfov_deg                      # horizontal field of view AFTER undistortion

The undistorted image keeps the centre's pixel scale (the new camera matrix is
the same K), so the metres-per-pixel maths in the rest of the program is
unchanged, and hfov_deg is the value to use for CAMERA_HORIZONTAL_FOV_DEG.
"""

import math
import os

import cv2
import numpy as np

CALIBRATION_FILE = "camera_calibration.npz"


class Undistorter:
    def __init__(self, K, dist, size):
        self.K, self.dist, self.size = K, dist, tuple(int(v) for v in size)
        w, h = self.size
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            K, dist, None, K, (w, h), cv2.CV_16SC2)
        # Maps for frames that were turned 180 degrees after capture (see
        # camera_orientation.py). The calibration is always in the raw sensor
        # orientation, so the maps are rotated to match - exactly equal to
        # "undistort, then rotate".
        mx, my = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_32FC1)
        mx_r = (w - 1) - cv2.rotate(mx, cv2.ROTATE_180)
        my_r = (h - 1) - cv2.rotate(my, cv2.ROTATE_180)
        self.map1_rot, self.map2_rot = cv2.convertMaps(mx_r, my_r, cv2.CV_16SC2)
        self.hfov_deg = math.degrees(2 * math.atan(w / (2.0 * K[0, 0])))
        self.vfov_deg = math.degrees(2 * math.atan(h / (2.0 * K[1, 1])))

    def apply(self, img, rotated=False):
        """rotated=True if the frame was turned 180 deg after capture (camera_orientation.ROTATE_180)."""
        if (img.shape[1], img.shape[0]) != self.size:
            raise ValueError(
                f"Image is {img.shape[1]}x{img.shape[0]} but the lens calibration is for "
                f"{self.size[0]}x{self.size[1]}. Use the same resolution.")
        if rotated:
            return cv2.remap(img, self.map1_rot, self.map2_rot, cv2.INTER_LINEAR)
        return cv2.remap(img, self.map1, self.map2, cv2.INTER_LINEAR)


def load_undistorter(path=CALIBRATION_FILE):
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return Undistorter(d["K"], d["dist"], d["size"])
