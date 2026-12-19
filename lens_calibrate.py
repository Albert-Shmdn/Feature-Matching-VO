"""
lens_calibrate.py - compute the camera matrix and lens distortion from the
checkerboard photos taken with lens_capture.py.

    python3 lens_calibrate.py

It tries two distortion models (standard, and a more flexible "rational" one for
strongly distorting lenses), keeps a few photos aside to test each model on
photos it has never seen, picks the better one, and saves camera_calibration.npz.

It prints:
  * RMS reprojection error  - how far (in pixels) the detected corners are from
    where the model says they should be. Under about 0.5 px is good, 0.5-1.0 is
    acceptable, over 1.0 means a bad board, blurry photos or too few angles.
  * the horizontal field of view the lens really gives (use it as
    CAMERA_HORIZONTAL_FOV_DEG - after undistortion this is the right number)
  * the distortion coefficients, and a before/after image (undistort_test.jpg)
"""

import glob
import math
import random

import cv2
import numpy as np

PATTERN = (9, 6)
SQUARE_MM = 25.0
IMAGE_GLOB = "lens_calib/img_*.png"
HOLD_OUT_FRACTION = 0.2
OUTPUT_FILE = "camera_calibration.npz"


def find_corners(paths):
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_MM
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    obj, img, names, size = [], [], [], None
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        size = (im.shape[1], im.shape[0])
        ok, c = cv2.findChessboardCorners(
            im, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            print(f"  board not found in {p} - skipped")
            continue
        c = cv2.cornerSubPix(im, c, (11, 11), (-1, -1), crit)
        obj.append(objp)
        img.append(c)
        names.append(p)
    return obj, img, names, size


def heldout_error(K, dist, obj, img):
    """Mean reprojection error on photos that were NOT used to fit the model."""
    errs = []
    for o, i in zip(obj, img):
        ok, rvec, tvec = cv2.solvePnP(o, i, K, dist)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(o, rvec, tvec, K, dist)
        errs.append(float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - i.reshape(-1, 2), axis=1))))
    return sum(errs) / len(errs) if errs else float("inf")


def main():
    paths = sorted(glob.glob(IMAGE_GLOB))
    print(f"{len(paths)} photos found")
    obj, img, names, size = find_corners(paths)
    n = len(obj)
    print(f"Board found in {n} photos, image size {size}")
    if n < 12:
        print("Too few usable photos - take at least 20-30 (see lens_capture.py tips).")
        return

    idx = list(range(n))
    random.Random(1).shuffle(idx)
    n_test = max(3, int(n * HOLD_OUT_FRACTION))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    pick = lambda lst, ids: [lst[i] for i in ids]

    models = {
        "standard": 0,
        "rational": cv2.CALIB_RATIONAL_MODEL,
    }
    scores = {}
    for name, flags in models.items():
        rms, K, dist, _, _ = cv2.calibrateCamera(
            pick(obj, train_idx), pick(img, train_idx), size, None, None, flags=flags)
        test_err = heldout_error(K, dist, pick(obj, test_idx), pick(img, test_idx))
        scores[name] = test_err
        print(f"  {name:8}: fit error {rms:.2f} px, error on unseen photos {test_err:.2f} px")

    best = min(scores, key=scores.get)
    print(f"-> using the {best} model (lower error on unseen photos)")

    # final fit on ALL photos with the chosen model
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None,
                                                     flags=models[best])
    w, h = size
    hfov = math.degrees(2 * math.atan(w / (2 * K[0, 0])))
    vfov = math.degrees(2 * math.atan(h / (2 * K[1, 1])))

    print("\n" + "=" * 60)
    print("RESULT")
    print("=" * 60)
    print(f"  RMS reprojection error : {rms:.2f} px   "
          f"({'good' if rms < 0.5 else 'acceptable' if rms < 1.0 else 'POOR - retake photos'})")
    print(f"  fx, fy                 : {K[0,0]:.1f}, {K[1,1]:.1f} px")
    print(f"  centre (cx, cy)        : {K[0,2]:.1f}, {K[1,2]:.1f}   (image centre is {w/2:.0f}, {h/2:.0f})")
    print(f"  distortion coefficients: {np.round(dist.ravel(), 4).tolist()}")
    print(f"  Horizontal FOV         : {hfov:.1f} deg  <- use for CAMERA_HORIZONTAL_FOV_DEG")
    print(f"  Vertical FOV           : {vfov:.1f} deg")

    np.savez(OUTPUT_FILE, K=K, dist=dist, size=np.array(size), rms=rms)
    print(f"\nSaved {OUTPUT_FILE}")

    # before / after picture
    from lens_undistort import Undistorter
    und = Undistorter(K, dist, size)
    sample = cv2.imread(names[0])
    both = np.hstack([cv2.resize(sample, (w // 2, h // 2)),
                      cv2.resize(und.apply(sample), (w // 2, h // 2))])
    cv2.imwrite("undistort_test.jpg", both)
    print("Saved undistort_test.jpg (left: original, right: corrected). "
          "Straight board edges should look straight on the right.")
    print(f"After undistortion the horizontal FOV is {und.hfov_deg:.1f} deg "
          "(that is the value the navigation program will use).")


if __name__ == "__main__":
    main()
