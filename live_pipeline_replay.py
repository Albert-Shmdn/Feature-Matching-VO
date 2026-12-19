"""
live_pipeline_replay.py
=============================================================
Camera-free version of live_pipeline.py. Instead of a live camera it
replays your recorded frames (frames_80_metadata.csv + vo80_frame_*.jpg),
running the same VO + adaptive satellite correction as the live loop.

What it tells you:
  1. Timing on the Pi: VO ms/frame, satellite-correction seconds, and
     whether the Pi keeps up with the frame rate you intend to run.
  2. Accuracy vs recorded GPS (same as combined_flight_loop.py).
  3. Optionally streams the result to a real Pixhawk as GPS_INPUT
     (set PIXHAWK_CONNECTION; PROPS OFF).

Run from the folder holding the frames, the CSV and
satellite_reference_index.pkl:
    python3 live_pipeline_replay.py
"""

import csv
import math
import os
import threading
import time

import cv2

import gps_denied_core as core

# =============================================================
# CONFIG
# =============================================================

METADATA_CSV = "frames_80_metadata.csv"

# None = pure benchmark, no Pixhawk needed.
# USB: "/dev/ttyACM0" @115200   TELEM2: "/dev/serial0" @921600
PIXHAWK_CONNECTION = None
PIXHAWK_BAUD = 115200

TRUE_AGL_ALTITUDE_M = 224.0          # the flight's true AGL (CSV holds MSL)
SCALE_CORRECTION_FACTOR = 0.000891   # validated value for the Air 2S 1080p frames

# Frame rate to simulate. Replay runs as fast as the CPU allows when 0.
# 5 means: pretend frames arrive every 0.2s and count overruns.
SIMULATED_FPS = 5.0
REALTIME_PACING = True               # True = actually sleep to hold SIMULATED_FPS
                                     # (use this when streaming to a Pixhawk)

SATELLITE_CORRECTION_INTERVAL = 10
ADAPTIVE_HEADING_THRESHOLD_DEG = 8.0
MIN_CORRECTION_INTERVAL = 3
BLEND_WEIGHT = 0.35
MIN_ALTITUDE_FOR_CORRECTION_M = 10.0

# Run VO on a smaller image (0.5 = half width/height, ~4x faster). The pixel
# displacement is multiplied back up, so the scale calibration is unchanged.
VO_DOWNSCALE = 0.5

# Run satellite correction in a background thread so VO and Pixhawk sends
# never wait for it. False = old blocking behaviour (for comparison).
BACKGROUND_CORRECTION = True

OUTPUT_CSV = "replay_path.csv"


class CorrectionWorker:
    """Runs satellite matching on its own thread. One job at a time; if busy,
    new requests are refused (skipped) rather than queued."""

    def __init__(self, reference_index):
        self.ref = reference_index
        self.busy = False
        self.result = None          # set by the thread, taken by the main loop
        self.lock = threading.Lock()

    def submit(self, gray, alt, heading, snap_lat, snap_lon, snap_time):
        with self.lock:
            if self.busy:
                return False
            self.busy = True
        threading.Thread(target=self._run, daemon=True,
                         args=(gray, alt, heading, snap_lat, snap_lon, snap_time)).start()
        return True

    def _run(self, gray, alt, heading, snap_lat, snap_lon, snap_time):
        res = None
        try:
            matches = core.match_frame_to_reference(gray, self.ref, alt)
            if matches:
                h, w = gray.shape
                gsd = core.calculate_gsd(alt, core.CAMERA_HORIZONTAL_FOV_DEG, w)
                corr = core.estimate_corrected_position(matches, w, h, gsd, heading)
                if corr is not None:
                    clat, clon = core.remove_measured_bias(corr["lat"], corr["lon"])
                    res = {"snap_lat": snap_lat, "snap_lon": snap_lon,
                           "corr_lat": clat, "corr_lon": clon,
                           "matches": len(matches), "snap_time": snap_time,
                           "done_time": time.time()}
        except Exception as e:
            print(f"  [correction thread error] {e}")
        finally:
            with self.lock:
                self.result = res
                self.busy = False

    def take(self):
        with self.lock:
            r, self.result = self.result, None
            return r


def main():
    core.use_air2s_constants()          # the replay footage is Air 2S
    core.SCALE_CORRECTION_FACTOR = SCALE_CORRECTION_FACTOR

    print("Loading reference index...")
    reference_index = core.load_reference_index()

    rows = core.load_frame_metadata(METADATA_CSV)
    print(f"Loaded {len(rows)} frames")
    if not rows:
        raise RuntimeError("Metadata CSV is empty")

    pixhawk = None
    if PIXHAWK_CONNECTION:
        from pixhawk_interface import PixhawkInterface
        pixhawk = PixhawkInterface(PIXHAWK_CONNECTION, baud=PIXHAWK_BAUD)
        pixhawk.request_data_streams()

    lat = float(rows[0]["lat"])
    lon = float(rows[0]["lon"])
    prev_gray = cv2.imread(rows[0]["filename"], cv2.IMREAD_GRAYSCALE)
    if prev_gray is None:
        raise FileNotFoundError(f"Could not read {rows[0]['filename']}")
    prev_heading = float(rows[0]["heading_deg"])
    frames_since, cum_heading = 0, 0.0

    worker = CorrectionWorker(reference_index) if BACKGROUND_CORRECTION else None
    frame_budget = 1.0 / SIMULATED_FPS if SIMULATED_FPS else None
    vo_times, corr_times, loop_times = [], [], []
    overruns = 0
    out = []

    print(f"\nStart: {lat:.6f}, {lon:.6f}\n")
    print(f"{'frame':<22}{'VO ms':>8}{'corr s':>9}{'loop s':>9}{'err m':>9}")

    try:
        for i in range(1, len(rows)):
            t_loop = time.time()
            r = rows[i]
            heading = float(r["heading_deg"])
            alt = TRUE_AGL_ALTITUDE_M

            curr_gray = cv2.imread(r["filename"], cv2.IMREAD_GRAYSCALE)
            if curr_gray is None:
                print(f"skip unreadable {r['filename']}")
                continue

            t0 = time.time()
            if VO_DOWNSCALE != 1.0:
                a = cv2.resize(prev_gray, None, fx=VO_DOWNSCALE, fy=VO_DOWNSCALE,
                               interpolation=cv2.INTER_AREA)
                b = cv2.resize(curr_gray, None, fx=VO_DOWNSCALE, fy=VO_DOWNSCALE,
                               interpolation=cv2.INTER_AREA)
            else:
                a, b = prev_gray, curr_gray
            disp = core.estimate_frame_displacement(a, b)
            if disp is not None:
                scale = core.calculate_scale(alt)
                k = 1.0 / VO_DOWNSCALE
                lat, lon = core.update_position(
                    lat, lon, disp["dx_px"] * k, disp["dy_px"] * k, heading, scale)
            vo_ms = (time.time() - t0) * 1000
            vo_times.append(vo_ms)

            cum_heading += abs((heading - prev_heading + 180) % 360 - 180)
            prev_heading = heading
            frames_since += 1

            corr_s = 0.0
            if worker is not None:
                r_ = worker.take()
                if r_ is not None:
                    # Apply only the DIFFERENCE the satellite found at snapshot time,
                    # so VO movement since then is kept.
                    lat += BLEND_WEIGHT * (r_["corr_lat"] - r_["snap_lat"])
                    lon += BLEND_WEIGHT * (r_["corr_lon"] - r_["snap_lon"])
                    lat_ms = (time.time() - r_["snap_time"])
                    corr_times.append(r_["done_time"] - r_["snap_time"])
                    print(f"  [correction applied] {r_['matches']} matches, "
                          f"latency {lat_ms:.1f}s")

            if (alt >= MIN_ALTITUDE_FOR_CORRECTION_M
                    and frames_since >= MIN_CORRECTION_INTERVAL
                    and (cum_heading >= ADAPTIVE_HEADING_THRESHOLD_DEG
                         or frames_since >= SATELLITE_CORRECTION_INTERVAL)):
                if worker is not None:
                    if worker.submit(curr_gray.copy(), alt, heading, lat, lon, time.time()):
                        frames_since, cum_heading = 0, 0.0
                else:
                    t0 = time.time()
                    matches = core.match_frame_to_reference(curr_gray, reference_index, alt)
                    if matches:
                        h, w = curr_gray.shape
                        gsd = core.calculate_gsd(alt, core.CAMERA_HORIZONTAL_FOV_DEG, w)
                        corr = core.estimate_corrected_position(matches, w, h, gsd, heading)
                        if corr is not None:
                            corr["lat"], corr["lon"] = core.remove_measured_bias(
                                corr["lat"], corr["lon"])
                            lat, lon = core.apply_correction(
                                lat, lon, corr, blend_weight=BLEND_WEIGHT)
                    corr_s = time.time() - t0
                    corr_times.append(corr_s)
                    frames_since, cum_heading = 0, 0.0

            if pixhawk:
                pixhawk.update(timeout=0.001)
                pixhawk.send_global_vision_position_estimate(lat, lon, alt)

            err = core.haversine_distance_m(
                lat, lon, float(r["lat"]), float(r["lon"]))
            loop_s = time.time() - t_loop

            if frame_budget and loop_s > frame_budget:
                overruns += 1
            loop_times.append(loop_s)
            out.append((r["filename"], lat, lon, err, vo_ms, corr_s, loop_s))
            flag = "  <-- OVERRUN" if frame_budget and loop_s > frame_budget else ""
            print(f"{r['filename']:<22}{vo_ms:>8.0f}{corr_s:>9.2f}{loop_s:>9.2f}{err:>9.1f}{flag}")

            if REALTIME_PACING and frame_budget and loop_s < frame_budget:
                time.sleep(frame_budget - loop_s)

            prev_gray = curr_gray
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        if worker is not None:
            while worker.busy:
                time.sleep(0.05)
        if pixhawk:
            pixhawk.close()

    with open(OUTPUT_CSV, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "lat", "lon", "error_m", "vo_ms", "corr_s", "loop_s"])
        wr.writerows(out)

    def avg(x):
        return sum(x) / len(x) if x else 0.0

    print("\n" + "=" * 52)
    print(f"SUMMARY (Pi timing; background={BACKGROUND_CORRECTION}, VO downscale={VO_DOWNSCALE})")
    print("=" * 52)
    print(f"Frames processed        : {len(loop_times)}")
    print(f"VO per frame            : mean {avg(vo_times):.0f} ms, max {max(vo_times, default=0):.0f} ms")
    print(f"Longest single loop     : {max(loop_times, default=0):.3f} s  (= longest Pixhawk send gap)")
    print(f"Satellite corrections   : {len(corr_times)}, "
          f"mean {avg(corr_times):.2f} s, max {max(corr_times, default=0):.2f} s")
    print(f"Mean loop time          : {avg(loop_times):.3f} s")
    if frame_budget:
        print(f"Overruns at {SIMULATED_FPS:g} fps    : {overruns} of {len(loop_times)}")
    if out:
        print(f"Final error vs real GPS : {out[-1][3]:.1f} m")
        print(f"Mean error              : {avg([o[3] for o in out]):.1f} m")
    print(f"Saved per-frame results to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
