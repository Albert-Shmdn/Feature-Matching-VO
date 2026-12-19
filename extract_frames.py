"""
Extract Frames from Calibration Flight Video
=============================================================
Takes your recorded flight video and pulls out individual frames at a
fixed time interval, saving them as numbered images along with a CSV
listing each frame's exact timestamp (seconds into the video).

These timestamps will later be matched against your airdata.com CSV
(which has real GPS/altitude/heading over time) so each extracted frame
can be paired with its true position - needed for VO calibration.
"""

import cv2
import os
import csv

# -------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------

VIDEO_PATH = "calibration_flight.mp4"   # your recorded flight video - rename to match, or edit this
OUTPUT_FOLDER = "calibration_frames"     # extracted frames will be saved here
FRAME_INTERVAL_SECONDS = 0.5             # extract one frame every X seconds
                                          # (0.5s is a reasonable starting point - closer together
                                          # = easier VO matching between frames, but more frames
                                          # to process. Adjust based on your flight speed - faster
                                          # ground speed needs a SHORTER interval to keep enough
                                          # overlap between consecutive frames.)

TIMESTAMPS_CSV_PATH = "frame_timestamps.csv"


# -------------------------------------------------------------
# Extract frames
# -------------------------------------------------------------

def extract_frames(video_path, output_folder, interval_seconds):
    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"Could not find {video_path} - make sure your video is in this folder "
            f"and VIDEO_PATH matches its exact filename."
        )

    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file {video_path} - check it's a valid video format.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0

    print(f"Video info: {fps:.1f} fps, {total_frames} total frames, ~{duration_sec:.1f} seconds long")

    frame_interval_count = max(1, int(round(fps * interval_seconds)))
    print(f"Extracting 1 frame every {frame_interval_count} video frames "
          f"(~every {interval_seconds}s)")

    saved_frames = []
    frame_index = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # end of video

        if frame_index % frame_interval_count == 0:
            timestamp_sec = frame_index / fps
            filename = f"frame_{saved_count:05d}.png"
            filepath = os.path.join(output_folder, filename)
            cv2.imwrite(filepath, frame)

            saved_frames.append({
                "filename": filename,
                "video_timestamp_sec": round(timestamp_sec, 3),
            })
            saved_count += 1

        frame_index += 1

    cap.release()

    # Save the timestamp list as a CSV, so we can later match these against
    # your airdata.com GPS/altitude/heading CSV
    with open(TIMESTAMPS_CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "video_timestamp_sec"])
        writer.writeheader()
        writer.writerows(saved_frames)

    print(f"\nExtracted {saved_count} frames to '{output_folder}/'")
    print(f"Timestamps saved to '{TIMESTAMPS_CSV_PATH}'")
    print(f"\nNEXT STEP: You'll need to figure out the REAL-WORLD start time")
    print(f"(date/time) this video recording began, so these video_timestamp_sec")
    print(f"values (seconds since video start) can be matched against the")
    print(f"datetime(utc) column in your airdata.com flight CSV.")


if __name__ == "__main__":
    extract_frames(VIDEO_PATH, OUTPUT_FOLDER, FRAME_INTERVAL_SECONDS)
