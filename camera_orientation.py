"""
camera_orientation.py - THE one place that says how the camera is mounted.

ROTATE_180 = True  : the camera is mounted backward, so every frame is turned 180
                     degrees right after capture (preview, recordings, live program).
ROTATE_180 = False : frames are used exactly as the sensor delivers them.

Rules so nothing goes wrong later:
  * Change it only here.
  * The recorder writes the setting into each recording/seg_NN/orientation.txt, and
    calibrate_new_camera.py reads it, so old and new recordings are never mixed up.
  * Lens calibration (lens_capture.py) always uses the raw sensor orientation, and
    lens_undistort.py converts it for rotated frames, so you never redo the lens
    calibration because of this setting.
  * gps_denied_run.py adds 180 deg to the mounting rotation offset by itself when
    this is True.
"""

ROTATE_180 = True

# Override from the terminal without editing this file, for one command:
#     ROTATE_180=0 python3 camera_preview.py
#     ROTATE_180=1 python3 record_calibration_switch.py
# or for the whole terminal session:
#     export ROTATE_180=0
# (accepted: 1/0, true/false, yes/no, on/off). Unset it to go back to the line above:
#     unset ROTATE_180
import os as _os
_env = _os.environ.get("ROTATE_180")
if _env is not None:
    ROTATE_180 = _env.strip().lower() in ("1", "true", "yes", "on")
    print(f"[camera_orientation] ROTATE_180 = {ROTATE_180} (from the terminal environment)")


def name():
    return "rot180" if ROTATE_180 else "raw"
