"""
gps_denied_run.py  -  the whole system in ONE program, running in a loop
=============================================================
Combines everything built so far:
  frame source -> visual odometry (fast, every frame)
               -> satellite correction (slow, background thread)
               -> position sent to the Pixhawk as GPS_INPUT at a steady rate

FRAME_SOURCE:
  "replay" : replays your recorded frames (frames_80_metadata.csv). Use this
             while the camera is not installed. With LOOP_FOREVER=True it
             restarts from the start position when the frames run out.
  "camera" : live Pi camera via rpicam-vid (pi_camera.py) (UNTESTED - for when the camera is
             installed; altitude/heading then come from the Pixhawk).

Pixhawk (through MAVProxy, as in the earlier test):
  PIXHAWK_CONNECTION = "udpin:127.0.0.1:14551"
Set it to None to run without a Pixhawk.

Stop with Ctrl+C. PROPS OFF for all bench tests.
"""

import csv
import threading
import time

import cv2

import gps_denied_core as core

# =============================================================
# CONFIG
# =============================================================

FRAME_SOURCE = "replay"                  # "replay" or "camera"

PIXHAWK_CONNECTION = "udpin:127.0.0.1:14551"
PIXHAWK_BAUD = 115200
SEND_RATE_HZ = 5.0

# --- replay source ---
METADATA_CSV = "frames_80_metadata.csv"
LOOP_FOREVER = True                      # restart from the start when frames run out
REPLAY_FPS = 5.0

# --- camera source ---
CAMERA_SIZE = (1920, 1200)
CAMERA_FPS = 5.0
START_LAT = 24.792712                    # known start position for a live run
START_LON = 93.966242
FAKE_ALTITUDE_OVERRIDE_M = None          # bench only; None = use Pixhawk altitude

# --- navigation ---
TRUE_AGL_ALTITUDE_M = 224.0              # replay only (the flight's true AGL)
# Replay footage (DJI Air 2S) uses its own constants (gps_denied_core.use_air2s_constants).
# The AR0234 camera constants live in gps_denied_core.py (one place, with the orientation).
SCALE_CORRECTION_FACTOR = 0.000891       # replay only
VO_DOWNSCALE = 0.5
SATELLITE_CORRECTION_INTERVAL = 10
ADAPTIVE_HEADING_THRESHOLD_DEG = 8.0
MIN_CORRECTION_INTERVAL = 3
BLEND_WEIGHT = 0.35
MIN_ALTITUDE_FOR_CORRECTION_M = 10.0

LOG_CSV = "run_log.csv"


# =============================================================
# Frame sources
# =============================================================

class ReplaySource:
    """Yields dicts: gray, alt, heading, truth (lat, lon), restart (True on the
    first frame of every pass)."""

    def __init__(self, csv_path, loop):
        self.rows = core.load_frame_metadata(csv_path)
        if len(self.rows) < 2:
            raise RuntimeError("Metadata CSV needs at least 2 frames")
        self.loop = loop
        self.fps = REPLAY_FPS
        self.start = (float(self.rows[0]["lat"]), float(self.rows[0]["lon"]))

    def frames(self):
        while True:
            for i, r in enumerate(self.rows):
                gray = cv2.imread(r["filename"], cv2.IMREAD_GRAYSCALE)
                if gray is None:
                    print(f"skip unreadable {r['filename']}")
                    continue
                yield {"gray": gray, "alt": TRUE_AGL_ALTITUDE_M,
                       "heading": float(r["heading_deg"]),
                       "truth": (float(r["lat"]), float(r["lon"])),
                       "restart": i == 0}
            if not self.loop:
                return

    def close(self):
        pass


class CameraSource:
    """Live Pi camera (via rpicam-vid). Altitude/heading from the Pixhawk."""

    def __init__(self, pixhawk, pix_lock):
        from pi_camera import PiCamera
        from lens_undistort import load_undistorter
        self.und = load_undistorter()
        if self.und is not None:
            core.CAMERA_HORIZONTAL_FOV_DEG = self.und.hfov_deg
            print(f"Lens calibration loaded: frames are undistorted, horizontal FOV "
                  f"{self.und.hfov_deg:.1f} deg")
        else:
            print("WARNING: no camera_calibration.npz - using raw, distorted frames.")
        self.cam = PiCamera(CAMERA_SIZE, fps=CAMERA_FPS)
        if not hasattr(self.cam, "rotate_180"):
            self.cam.stop()
            raise SystemExit("STOP: your pi_camera.py is an OLD version (it cannot turn frames 180 deg). "
                             "Replace ~/Py/pi_camera.py with the newest one.")
        self.pixhawk, self.pix_lock = pixhawk, pix_lock
        self.fps = CAMERA_FPS
        self.start = (START_LAT, START_LON)

    def frames(self):
        first = True
        while True:
            with self.pix_lock:
                self.pixhawk.update(timeout=0.01)
                alt = self.pixhawk.get_altitude_m()
                heading = self.pixhawk.get_heading_deg()
            if FAKE_ALTITUDE_OVERRIDE_M is not None:
                alt = FAKE_ALTITUDE_OVERRIDE_M
            rgb = self.cam.capture_array()
            if alt is None or heading is None:
                continue
            gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
            if self.und is not None:
                gray = self.und.apply(gray, rotated=self.cam.rotate_180)
            yield {"gray": gray, "alt": alt,
                   "heading": heading, "truth": None, "restart": first}
            first = False

    def close(self):
        self.cam.stop()


# =============================================================
# Background satellite correction
# =============================================================

class CorrectionWorker:
    """One satellite match at a time, on its own thread. A request made while
    busy is refused, not queued."""

    def __init__(self, reference_index):
        self.ref = reference_index
        self.busy = False
        self.result = None
        self.lock = threading.Lock()

    def submit(self, gray, alt, heading, snap_lat, snap_lon):
        with self.lock:
            if self.busy:
                return False
            self.busy = True
        threading.Thread(target=self._run, daemon=True,
                         args=(gray, alt, heading, snap_lat, snap_lon, time.time())).start()
        return True

    def _run(self, gray, alt, heading, snap_lat, snap_lon, snap_time):
        res = None
        try:
            matches = core.match_frame_to_reference(gray, self.ref, alt)
            if matches:
                h, w = gray.shape
                gsd = core.calculate_gsd(alt, core.CAMERA_HORIZONTAL_FOV_DEG, w)
                if core.SAT_VERIFY:
                    v = core.estimate_position_verified(matches, w, h, self.ref, heading)
                    if v["accepted"]:
                        clat, clon = core.remove_measured_bias(v["lat"], v["lon"])
                        jump = core.haversine_distance_m(snap_lat, snap_lon, clat, clon)
                        strong = (v["inliers"] >= core.SAT_STRONG_INLIERS
                                  and v["inliers"] >= core.SAT_STRONG_RATIO * v["matches"])
                        if jump > core.SAT_MAX_JUMP_M and not strong:
                            v["accepted"], v["reason"] = False, f"jump {jump:.0f} m"
                    res = {"snap_lat": snap_lat, "snap_lon": snap_lon, "matches": v["matches"],
                           "snap_time": snap_time, "accepted": v["accepted"], "reason": v["reason"],
                           "inliers": v["inliers"], "scale_ratio": v["scale_ratio"],
                           "rot_err_deg": v["rot_err_deg"]}
                    if v["accepted"]:
                        res["corr_lat"], res["corr_lon"] = clat, clon
                    else:
                        # naive estimate, kept only so the log can show how wrong a rejected fix was
                        corr = core.estimate_corrected_position(matches, w, h, gsd, heading)
                        if corr is not None:
                            res["corr_lat"], res["corr_lon"] = core.remove_measured_bias(
                                corr["lat"], corr["lon"])
                        else:
                            res["corr_lat"] = res["corr_lon"] = None
                else:
                    corr = core.estimate_corrected_position(matches, w, h, gsd, heading)
                    if corr is not None:
                        clat, clon = core.remove_measured_bias(corr["lat"], corr["lon"])
                        res = {"snap_lat": snap_lat, "snap_lon": snap_lon,
                               "corr_lat": clat, "corr_lon": clon, "matches": len(matches),
                               "snap_time": snap_time, "accepted": True, "reason": "",
                               "inliers": len(matches), "scale_ratio": float("nan"),
                               "rot_err_deg": float("nan")}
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

    def cancel_pending(self):
        """Discard any in-flight result (used when the position is reset)."""
        with self.lock:
            self.result = None


# =============================================================
# Steady Pixhawk sender (its own thread, independent of VO speed)
# =============================================================

class Sender:
    def __init__(self, pixhawk, pix_lock, rate_hz):
        self.pixhawk, self.pix_lock = pixhawk, pix_lock
        self.period = 1.0 / rate_hz
        self.state = None            # (lat, lon, alt)
        self.state_lock = threading.Lock()
        self.stop_flag = False
        self.sent = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def set(self, lat, lon, alt):
        with self.state_lock:
            self.state = (lat, lon, alt)

    def _loop(self):
        nxt = time.time()
        while not self.stop_flag:
            with self.state_lock:
                s = self.state
            if s is not None and self.pixhawk is not None:
                try:
                    with self.pix_lock:
                        self.pixhawk.send_global_vision_position_estimate(*s)
                    self.sent += 1
                except Exception as e:
                    print(f"  [send error] {e}")
            nxt += self.period
            time.sleep(max(0.0, nxt - time.time()))

    def stop(self):
        self.stop_flag = True
        self.thread.join(timeout=1.0)


# =============================================================
# Main loop
# =============================================================

def main():
    if FRAME_SOURCE == "camera":
        import camera_orientation
        print(f"Camera constants: scale {core.SCALE_CORRECTION_FACTOR}, "
              f"rotation {core.CAMERA_MOUNTING_ROTATION_OFFSET_DEG:.1f} deg "
              f"(camera_orientation: {camera_orientation.name()}), flip {core.FLIP_Y_AXIS}")
    else:
        core.use_air2s_constants()
        core.SCALE_CORRECTION_FACTOR = SCALE_CORRECTION_FACTOR

    print("Loading satellite reference index...")
    reference_index = core.load_reference_index()
    worker = CorrectionWorker(reference_index)

    pixhawk, pix_lock = None, threading.Lock()
    if PIXHAWK_CONNECTION:
        from pixhawk_interface import PixhawkInterface
        pixhawk = PixhawkInterface(PIXHAWK_CONNECTION, baud=PIXHAWK_BAUD)
        pixhawk.request_data_streams()
    else:
        print("No Pixhawk configured - running without sending.")

    if FRAME_SOURCE == "replay":
        source = ReplaySource(METADATA_CSV, LOOP_FOREVER)
    elif FRAME_SOURCE == "camera":
        if pixhawk is None:
            raise RuntimeError("Camera mode needs a Pixhawk for altitude/heading")
        if FAKE_ALTITUDE_OVERRIDE_M is not None:
            print("WARNING: FAKE_ALTITUDE_OVERRIDE_M is active - bench use only!")
        source = CameraSource(pixhawk, pix_lock)
    else:
        raise ValueError("FRAME_SOURCE must be 'replay' or 'camera'")

    sender = Sender(pixhawk, pix_lock, SEND_RATE_HZ)
    sender.start()

    budget = 1.0 / source.fps
    lat, lon = source.start
    prev_gray, prev_heading = None, None
    frames_since, cum_heading = 0, 0.0
    pass_no = 0
    pass_errs, vo_times, overruns, total = [], [], 0, 0
    log = []

    print(f"\nRunning ({FRAME_SOURCE}). Ctrl+C to stop.\n")
    try:
        for f in source.frames():
            t_loop = time.time()
            gray, alt, heading = f["gray"], f["alt"], f["heading"]

            if f["restart"]:
                if pass_errs:
                    print(f"--- pass {pass_no} done: final error {pass_errs[-1]:.1f} m, "
                          f"mean {sum(pass_errs)/len(pass_errs):.1f} m ---")
                pass_no += 1
                pass_errs = []
                lat, lon = source.start
                worker.cancel_pending()
                prev_gray, prev_heading = gray, heading
                frames_since, cum_heading = 0, 0.0
                sender.set(lat, lon, alt)
                print(f"=== pass {pass_no}: start {lat:.6f}, {lon:.6f} ===")
                continue

            # --- visual odometry (downscaled) ---
            t0 = time.time()
            if VO_DOWNSCALE != 1.0:
                a = cv2.resize(prev_gray, None, fx=VO_DOWNSCALE, fy=VO_DOWNSCALE,
                               interpolation=cv2.INTER_AREA)
                b = cv2.resize(gray, None, fx=VO_DOWNSCALE, fy=VO_DOWNSCALE,
                               interpolation=cv2.INTER_AREA)
            else:
                a, b = prev_gray, gray
            disp = core.estimate_frame_displacement(a, b)
            if disp is not None:
                k = 1.0 / VO_DOWNSCALE
                lat, lon = core.update_position(
                    lat, lon, disp["dx_px"] * k, disp["dy_px"] * k, heading,
                    core.calculate_scale(alt))
            vo_times.append((time.time() - t0) * 1000)

            # --- apply a finished satellite correction (difference at snapshot time) ---
            r_ = worker.take()
            if r_ is not None and not r_["accepted"]:
                print(f"  [satellite fix REJECTED] {r_['reason']} ({r_['matches']} matches)")
            elif r_ is not None:
                lat += BLEND_WEIGHT * (r_["corr_lat"] - r_["snap_lat"])
                lon += BLEND_WEIGHT * (r_["corr_lon"] - r_["snap_lon"])
                print(f"  [correction applied] {r_['inliers']}/{r_['matches']} agreeing matches, "
                      f"latency {time.time() - r_['snap_time']:.1f}s")

            # --- decide whether to start a new satellite correction ---
            cum_heading += abs((heading - prev_heading + 180) % 360 - 180)
            prev_heading = heading
            frames_since += 1
            if (alt >= MIN_ALTITUDE_FOR_CORRECTION_M
                    and frames_since >= MIN_CORRECTION_INTERVAL
                    and (cum_heading >= ADAPTIVE_HEADING_THRESHOLD_DEG
                         or frames_since >= SATELLITE_CORRECTION_INTERVAL)):
                if worker.submit(gray.copy(), alt, heading, lat, lon):
                    frames_since, cum_heading = 0, 0.0

            sender.set(lat, lon, alt)
            prev_gray = gray

            err = None
            if f["truth"] is not None:
                err = core.haversine_distance_m(lat, lon, *f["truth"])
                pass_errs.append(err)
            loop_s = time.time() - t_loop
            total += 1
            if loop_s > budget:
                overruns += 1
            log.append((pass_no, lat, lon, err if err is not None else "", loop_s))
            if total % 10 == 0:
                e = f"{err:.1f} m" if err is not None else "n/a"
                print(f"  pass {pass_no} frame {total}: {lat:.6f}, {lon:.6f}  "
                      f"err {e}  VO {vo_times[-1]:.0f} ms  sent {sender.sent}")

            if loop_s < budget:
                time.sleep(budget - loop_s)

    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        sender.stop()
        while worker.busy:
            time.sleep(0.05)
        source.close()
        if pixhawk:
            pixhawk.close()
        with open(LOG_CSV, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["pass", "lat", "lon", "error_m", "loop_s"])
            w.writerows(log)
        print(f"\nFrames: {total}, overruns: {overruns}, GPS_INPUT messages sent: {sender.sent}")
        if vo_times:
            print(f"VO mean {sum(vo_times)/len(vo_times):.0f} ms")
        print(f"Log saved to {LOG_CSV}")


if __name__ == "__main__":
    main()
