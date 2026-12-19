"""
camera_check.py  -  bench checks for the new camera (AR0234, 1920x1200)
=============================================================
Run on the Pi with the camera connected (no Pixhawk needed).

    python3 camera_check.py            # capture test: size, fps, sharpness, VO speed
    python3 camera_check.py fov 0.62 0.45
                                       # FOV from a measurement: the visible
                                       # width of a ruler/tape in metres (0.62)
                                       # and the camera-to-surface height (0.45)

The capture test saves check_1.jpg ... check_3.jpg so you can look at them.
"""

import math
import sys
import time

import cv2

import gps_denied_core as core

CAMERA_SIZE = (1920, 1200)
NUM_FRAMES = 60


def fov_from_measurement(visible_width_m, height_m):
    fov = math.degrees(2 * math.atan((visible_width_m / 2) / height_m))
    print(f"Horizontal FOV = {fov:.1f} degrees")
    print("Repeat 2-3 times at different heights and average the results, then set")
    print("CAMERA_HORIZONTAL_FOV_DEG in gps_denied_core.py.")


def capture_test():
    from pi_camera import PiCamera

    cam = PiCamera(CAMERA_SIZE, fps=30)
    time.sleep(1.0)    # let auto-exposure settle

    frames, stamps = [], []
    t0 = time.time()
    for _ in range(NUM_FRAMES):
        rgb = cam.capture_array()
        stamps.append(time.time())
        frames.append(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY))
    cam.stop()

    h, w = frames[0].shape
    elapsed = stamps[-1] - t0
    print(f"\nFrame shape (rows, cols): {frames[0].shape}   "
          f"-> expected ({CAMERA_SIZE[1]}, {CAMERA_SIZE[0]})")
    if (w, h) != CAMERA_SIZE:
        print("  WARNING: not the size you asked for. The scale calibration depends on "
              "this width, so decide on one size and keep it.")
    print(f"Capture rate: {NUM_FRAMES / elapsed:.1f} fps  (back-to-back, no processing)")

    sharp = [cv2.Laplacian(f, cv2.CV_64F).var() for f in frames]
    print(f"Sharpness (Laplacian variance): mean {sum(sharp)/len(sharp):.0f}, "
          f"min {min(sharp):.0f}   (low numbers = blurry or featureless scene)")

    for i, idx in enumerate([0, NUM_FRAMES // 2, NUM_FRAMES - 1], start=1):
        cv2.imwrite(f"check_{i}.jpg", frames[idx])
    print("Saved check_1.jpg, check_2.jpg, check_3.jpg - open them and look.")

    orb = cv2.ORB_create(nfeatures=core.ORB_NUM_FEATURES)
    kps = [len(orb.detect(f, None)) for f in frames[:10]]
    print(f"ORB keypoints per frame (full size): about {sum(kps)//len(kps)}")

    # VO speed on consecutive frames, same downscale as gps_denied_run.py
    k = 0.5
    times, matches = [], []
    for a, b in zip(frames[:-1:6], frames[1::6]):
        sa = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        sb = cv2.resize(b, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        t = time.time()
        d = core.estimate_frame_displacement(sa, sb)
        times.append((time.time() - t) * 1000)
        if d is not None:
            matches.append(d["num_matches"])
    print(f"VO at half size: mean {sum(times)/len(times):.0f} ms per frame pair; "
          f"matches found: {matches if matches else 'NONE (scene too plain / out of focus)'}")
    print("\nTip: point the camera at textured ground (gravel, grass, tiles) and move it "
          "slowly while running this. A plain wall gives no matches.")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "fov":
        fov_from_measurement(float(sys.argv[2]), float(sys.argv[3]))
    else:
        capture_test()
