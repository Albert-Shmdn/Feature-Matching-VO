"""
lens_capture.py - take checkerboard photos for lens calibration.

Run on the Pi's desktop (needs a screen), with the camera pointing at a printed
checkerboard (see make_checkerboard.py):

    python3 lens_capture.py

Keys (click the preview window first):
    SPACE  save the current frame (only works while the board is detected - green)
    q      finish

How to get a good calibration (aim for 25-40 saved photos):
  * Move the board to ALL parts of the image, especially the corners and edges -
    that's where this wide lens distorts most. The grid on screen shows which
    parts of the image you have covered (filled = covered).
  * Tilt the board in different directions (up to about 45 degrees), and vary the
    distance (near and far), but keep the whole board in view.
  * Keep the board still and sharp when you press SPACE. Keep the board FLAT.
  * Don't change the camera's focus, lens or mounting afterwards - the
    calibration only holds for exactly this setup.
Use the same resolution as flight: 1920x1200.
"""

import os
import time

import cv2
import numpy as np

from pi_camera import PiCamera

CAMERA_SIZE = (1920, 1200)
PATTERN = (9, 6)               # inner corners: (columns, rows) -> 10 x 7 squares
OUTPUT_DIR = "lens_calib"
SHOW_WIDTH = 960
GRID = (4, 3)                  # coverage grid shown on screen (cols, rows)

os.makedirs(OUTPUT_DIR, exist_ok=True)
saved = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith(".png")])
covered = np.zeros((GRID[1], GRID[0]), bool)

cam = PiCamera(CAMERA_SIZE, fps=10)
print(f"{saved} photos already in {OUTPUT_DIR}/. SPACE = save, q = quit.")
try:
    while True:
        frame = cam.capture_array()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        # detect on a half-size copy for speed, then scale the corners back up
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        found, corners = cv2.findChessboardCorners(
            small, PATTERN,
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)

        view = cv2.resize(frame, (SHOW_WIDTH, int(h * SHOW_WIDTH / w)))
        vh, vw = view.shape[:2]
        if found:
            c = corners.reshape(-1, 2) * 2.0 * (SHOW_WIDTH / w)
            cv2.drawChessboardCorners(view, PATTERN, c.reshape(-1, 1, 2).astype(np.float32), True)

        # coverage grid
        for gy in range(GRID[1]):
            for gx in range(GRID[0]):
                x1, y1 = int(gx * vw / GRID[0]), int(gy * vh / GRID[1])
                x2, y2 = int((gx + 1) * vw / GRID[0]), int((gy + 1) * vh / GRID[1])
                cv2.rectangle(view, (x1, y1), (x2, y2),
                              (0, 200, 0) if covered[gy, gx] else (80, 80, 80), 1)
        status = "BOARD FOUND - press SPACE" if found else "no board"
        cv2.putText(view, f"{status}   saved: {saved}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("lens calibration capture", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and found:
            saved += 1
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"img_{saved:03d}.png"), frame)
            full = corners.reshape(-1, 2) * 2.0
            gx = np.clip((full[:, 0] / w * GRID[0]).astype(int), 0, GRID[0] - 1)
            gy = np.clip((full[:, 1] / h * GRID[1]).astype(int), 0, GRID[1] - 1)
            covered[gy, gx] = True
            print(f"saved img_{saved:03d}.png")
            time.sleep(0.3)
except KeyboardInterrupt:
    pass
finally:
    cam.stop()
    cv2.destroyAllWindows()
    print(f"Done: {saved} photos in {OUTPUT_DIR}/. Next: python3 lens_calibrate.py")
