"""
test_reference_image_matching.py
=============================================================
Point your phone camera at a printed or on-screen copy of reference.png,
then run this - it captures one frame and tests whether satellite
correction can actually find matches. Uses a MANUALLY SPECIFIED altitude
(not real Pixhawk data), since indoor testing has no meaningful altitude.
"""

import cv2
import gps_denied_core as core

CAMERA_URL = "http://192.168.0.109:8080/video"
FAKE_ALTITUDE_M = 224.0   # pretend we're at a realistic flight altitude,
                            # since indoor real altitude is meaningless

print("Connecting to phone camera...")
cap = cv2.VideoCapture(CAMERA_URL)
ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Could not capture frame from phone camera")

gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
cv2.imwrite("test_capture.jpg", frame)
print("Saved captured frame as test_capture.jpg")

print("Loading reference index...")
reference_index = core.load_reference_index()

print(f"Matching against reference (using fake altitude={FAKE_ALTITUDE_M}m for this test)...")
matches = core.match_frame_to_reference(gray, reference_index, FAKE_ALTITUDE_M)
print(f"\n>>> Found {len(matches)} good matches")

if len(matches) == 0:
    print(">>> No matches - check that the camera is genuinely pointed at the reference image,")
    print(">>> well-lit, filling a reasonable portion of frame, and roughly not too zoomed in/out.")
else:
    print(">>> Matching is working - satellite correction logic is functioning correctly.")
