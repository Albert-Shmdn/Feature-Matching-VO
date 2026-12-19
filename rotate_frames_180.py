"""
rotate_frames_180.py - make a rotated-by-180-degrees copy of recorded frames
============================================================================
Your originals are NOT changed. For each segment folder you give, it writes a
new folder  recording_rot180/<segment name>/  with every frame turned 180 degrees
and the same rec_metadata.csv copied alongside.

    python3 rotate_frames_180.py recording/seg_01
    python3 rotate_frames_180.py recording/seg_01 recording/seg_02
    python3 rotate_frames_180.py            # = every recording/seg_* folder

Then calibrate the new copy:
    python3 calibrate_new_camera.py recording_rot180/seg_01
"""
import glob
import os
import shutil
import sys

import cv2

OUT_ROOT = "recording_rot180"
JPEG_QUALITY = 95


def rotate_segment(folder):
    folder = folder.rstrip("/")
    name = os.path.basename(folder)
    out = os.path.join(OUT_ROOT, name)
    os.makedirs(out, exist_ok=True)
    meta = os.path.join(folder, "rec_metadata.csv")
    if not os.path.exists(meta):
        print(f"{folder}: no rec_metadata.csv, skipped")
        return
    shutil.copy(meta, os.path.join(out, "rec_metadata.csv"))
    files = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    done = 0
    for f in files:
        img = cv2.imread(os.path.join(folder, f))
        if img is None:
            print(f"  could not read {f}, skipped")
            continue
        img = cv2.rotate(img, cv2.ROTATE_180)
        cv2.imwrite(os.path.join(out, f), img,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        done += 1
    print(f"{folder}: {done} frames rotated 180 deg -> {out}")


def main():
    folders = sys.argv[1:] or sorted(glob.glob("recording/seg_*"))
    if not folders:
        print("No segment folders found. Example: python3 rotate_frames_180.py recording/seg_01")
        return
    for fo in folders:
        rotate_segment(fo)


if __name__ == "__main__":
    main()
