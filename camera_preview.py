"""
camera_preview.py - live preview of the camera on the Pi's screen.
Uses the same 1920x1200 setup as the recorder and navigation programs, scaled
down to fit the window. Press q (with the preview window selected) or Ctrl+C
in the terminal to quit.

Run it from a terminal on the Pi's desktop (not over plain SSH).
"""

import time

import cv2
from pi_camera import PiCamera

CAMERA_SIZE = (1920, 1200)
SHOW_WIDTH = 960            # preview window width in pixels

cam = PiCamera(CAMERA_SIZE, fps=15)

n, t0 = 0, time.time()
fps = 0.0
try:
    while True:
        frame = cam.capture_array()          # BGR order, as OpenCV expects
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (SHOW_WIDTH, int(h * SHOW_WIDTH / w)))
        n += 1
        if n % 10 == 0:
            fps = 10 / (time.time() - t0)
            t0 = time.time()
        cv2.putText(small, f"{w}x{h}  {fps:.1f} fps", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("camera preview (q to quit)", small)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
except KeyboardInterrupt:
    pass
finally:
    cam.stop()
    cv2.destroyAllWindows()
