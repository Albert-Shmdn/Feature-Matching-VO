"""
make_checkerboard.py - makes a printable checkerboard for lens calibration.

    python3 make_checkerboard.py

Writes checkerboard_A4.png: 10 x 7 squares (so 9 x 6 inner corners, which is what
lens_capture.py and lens_calibrate.py expect), 25 mm squares, on an A4 landscape
page at 300 dpi.

PRINT IT AT 100% SCALE (no "fit to page"), and glue it onto something FLAT and
stiff (a book board, glass, a flat tray). A curved or wrinkled board ruins the
calibration. Matt paper, not glossy (reflections hide the corners).
(The square size does not affect the lens calibration itself.)
"""

import cv2
import numpy as np

DPI = 300
MM = DPI / 25.4
SQUARES_X, SQUARES_Y = 10, 7
SQUARE_MM = 25.0
PAGE_W_MM, PAGE_H_MM = 297.0, 210.0

page = np.full((int(PAGE_H_MM * MM), int(PAGE_W_MM * MM)), 255, np.uint8)
board_w, board_h = int(SQUARES_X * SQUARE_MM * MM), int(SQUARES_Y * SQUARE_MM * MM)
x0, y0 = (page.shape[1] - board_w) // 2, (page.shape[0] - board_h) // 2
sq = int(SQUARE_MM * MM)
for r in range(SQUARES_Y):
    for c in range(SQUARES_X):
        if (r + c) % 2 == 0:
            page[y0 + r * sq: y0 + (r + 1) * sq, x0 + c * sq: x0 + (c + 1) * sq] = 0
cv2.imwrite("checkerboard_A4.png", page)
print(f"Saved checkerboard_A4.png ({SQUARES_X}x{SQUARES_Y} squares of {SQUARE_MM:.0f} mm). "
      "Print at 100% scale on A4 landscape.")
