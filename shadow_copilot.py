"""
shadow_copilot.py  -  the Pi rides along as a CO-PILOT and only WATCHES
=============================================================
The drone flies on its real GPS. The Pi, in parallel, does everything the GPS-denied
system would do (camera -> visual odometry -> satellite correction) and LOGS how far its
position is from the real GPS. It sends NOTHING to the Pixhawk (no GPS_INPUT, no
commands), so it cannot affect the flight. The only thing it transmits is the usual
request for telemetry streams (set REQUEST_STREAMS = False if you do not want even that;
then the SR2_* stream rates on the Pixhawk must already be set).

Two tracks are kept from the SAME camera frames, both started at the real GPS position
when the drone is airborne:
    vo_only : visual odometry alone  -> shows how fast VO drifts
    fused   : VO + satellite correction -> shows what the real system would have done
Each satellite fix is also compared with the real GPS (satellite_fixes.csv), which gives
the data for the satellite bias calibration.

Run it (Pi wired to the Pixhawk TELEM2, as for the recorder):
    python3 shadow_copilot.py                # SWITCH mode: you flip the transmitter switch when the
                                             #   drone is at working height (about 200 m); tracking
                                             #   starts from the real GPS position at that moment,
                                             #   and stops when you flip the switch back (or on disarm)
    python3 shadow_copilot.py --airborne     # starts by itself once armed and above START_ALT_M
    python3 shadow_copilot.py --now          # start tracking immediately (bench / walking test)
    python3 shadow_copilot.py --no-satellite # VO only
    python3 shadow_copilot.py monitor        # print the RC channels, to find your switch (props OFF)

Every run writes shadow_logs/run_YYYYmmdd_HHMMSS/:
    track.csv            one row per frame: GPS, vo_only, fused, errors
    satellite_fixes.csv  each satellite fix vs the real GPS (north/east error)
    summary.txt          the numbers printed at the end
    frames/              camera frames at SAVE_FPS + rec_metadata.csv + orientation.txt
                         (usable by calibrate_new_camera.py)
Then:  python3 shadow_plot.py shadow_logs/run_...   (map + error graph)

PROPS OFF / no flight needed to try it: use --now and carry the Pi + camera outdoors, or
run it on the bench to check that everything starts.
"""

import collections
import csv
import math
import os
import re
import shutil
import statistics
import sys, inspect
import time

import cv2

import gps_denied_core as core
import gps_denied_run as run          # re-uses CorrectionWorker and the tuning values
import camera_orientation

# =============================================================
# CONFIG
# =============================================================

PIXHAWK_CONNECTION = "/dev/ttyAMA0"     # Pi 5 GPIO UART
PIXHAWK_BAUD = 57600                    # must match SERIAL2_BAUD
REQUEST_STREAMS = True                  # same as record_calibration_switch.py

CAMERA_SIZE = (1920, 1200)
CAMERA_FPS = 5.0                        # VO / tracking rate
VO_DOWNSCALE = 0.5                      # must match the calibration and gps_denied_run.py

# START_MODE "switch"   : tracking starts when you flip the switch ON (and the drone is at least
#                          SWITCH_MIN_ALT_M high, with a good GPS fix) and stops when you flip it OFF.
# START_MODE "airborne" : starts by itself when armed and above START_ALT_M.
# START_MODE "now"      : starts immediately.   (command line: --airborne / --now)
START_MODE = "switch"
RC_CHANNEL = 7                          # the transmitter channel your switch is on (same as the recorder)
RC_ON_ABOVE = 1700                      # PWM above this = switch ON
RC_OFF_BELOW = 1300                     # PWM below this = switch OFF
RC_STALE_S = 1.0                        # RC data older than this = unknown; a dropout never ends a run
SWITCH_MIN_ALT_M = 150.0                # ignore the switch below this height (accidental flips on the ground)
START_ALT_M = 30.0                      # only for START_MODE "airborne"
MIN_FIX_TYPE = 3
MIN_SATELLITES = 8
# When to stop and report: disarmed, or below LAND_BELOW_M for LAND_HOLD_S seconds.
LAND_BELOW_M = 10.0
LAND_HOLD_S = 5.0

TRUE_AGL_OVERRIDE_M = None              # None = Pixhawk height above home (as in the calibration)
MAX_TELEMETRY_AGE_S = 1.0               # skip frames if the Pixhawk data is older than this

ENABLE_SATELLITE = True
SAVE_FRAMES = True
SAVE_FPS = 1.0
JPEG_QUALITY = 90
MIN_FREE_GB = 1.0
LOG_ROOT = "shadow_logs"


# =============================================================
# Pixhawk (read only)
# =============================================================

class Telemetry:
    def __init__(self, master):
        self.master = master
        self.lat = self.lon = self.rel_alt = self.heading = None
        self.fix_type = self.sats = None
        self.armed = False
        self.stamp = 0.0
        self.rc_pwm = None
        self.rc_stamp = 0.0
        self.all_rc = {}
        self._switch_on = False

    def poll(self):
        from pymavlink import mavutil
        while True:
            msg = self.master.recv_match(
                type=["HEARTBEAT", "GLOBAL_POSITION_INT", "VFR_HUD", "GPS_RAW_INT", "RC_CHANNELS"],
                blocking=False)
            if msg is None:
                return
            t = msg.get_type()
            if t == "GLOBAL_POSITION_INT":
                self.lat, self.lon = msg.lat / 1e7, msg.lon / 1e7
                self.rel_alt = msg.relative_alt / 1000.0
                self.stamp = time.time()
            elif t == "VFR_HUD":
                self.heading = float(msg.heading)
            elif t == "GPS_RAW_INT":
                self.fix_type, self.sats = msg.fix_type, msg.satellites_visible
            elif t == "RC_CHANNELS":
                self.all_rc = {i: getattr(msg, f"chan{i}_raw", 0) for i in range(1, 17)}
                pwm = self.all_rc.get(RC_CHANNEL)
                self.rc_pwm = pwm if pwm not in (None, 0, 65535) else None   # 0/65535 = no signal
                self.rc_stamp = time.time()
            elif t == "HEARTBEAT":
                if msg.type != mavutil.mavlink.MAV_TYPE_GCS:
                    self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)

    def switch(self):
        """True = ON, False = OFF, None = unknown (no/stale RC data). Has hysteresis."""
        if self.rc_pwm is None or time.time() - self.rc_stamp > RC_STALE_S:
            return None
        if self._switch_on:
            self._switch_on = self.rc_pwm >= RC_OFF_BELOW
        else:
            self._switch_on = self.rc_pwm > RC_ON_ABOVE
        return self._switch_on

    def ready(self):
        return None not in (self.lat, self.lon, self.rel_alt, self.heading)

    def fresh(self):
        return self.ready() and time.time() - self.stamp <= MAX_TELEMETRY_AGE_S

    def good_gps(self):
        return (self.fix_type is not None and self.fix_type >= MIN_FIX_TYPE
                and self.sats is not None and self.sats >= MIN_SATELLITES)


def connect():
    from pymavlink import mavutil
    print(f"Connecting to Pixhawk on {PIXHAWK_CONNECTION} ...")
    master = mavutil.mavlink_connection(PIXHAWK_CONNECTION, baud=PIXHAWK_BAUD)
    if master.wait_heartbeat(timeout=10) is None:
        raise RuntimeError("No heartbeat from the Pixhawk")
    if REQUEST_STREAMS:
        master.mav.request_data_stream_send(
            master.target_system, master.target_component,
            mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)
    return master


# =============================================================
# Helpers
# =============================================================

def dist_m(a, b):
    return core.haversine_distance_m(a[0], a[1], b[0], b[1])


def ne_error_m(lat, lon, ref_lat, ref_lon):
    north = (lat - ref_lat) * 111320.0
    east = (lon - ref_lon) * 111320.0 * math.cos(math.radians(ref_lat))
    return north, east


def percentile(values, p):
    if not values:
        return float("nan")
    v = sorted(values)
    k = min(len(v) - 1, int(round(p / 100.0 * (len(v) - 1))))
    return v[k]


def nearest_gps(history, t):
    """GPS (lat, lon) from the history entry closest in time to t."""
    best = min(history, key=lambda h: abs(h[0] - t))
    return best[1], best[2]


# =============================================================
# One tracking run (take-off ... landing)
# =============================================================

class Run:
    def __init__(self, tel, cam, und, worker, start_gps, start_time):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(LOG_ROOT, f"run_{stamp}")
        os.makedirs(self.dir, exist_ok=True)
        self.frames_dir = os.path.join(self.dir, "frames")
        if SAVE_FRAMES:
            os.makedirs(self.frames_dir, exist_ok=True)
            with open(os.path.join(self.frames_dir, "orientation.txt"), "w") as f:
                f.write(camera_orientation.name() + "\n")
            self.meta_fh = open(os.path.join(self.frames_dir, "rec_metadata.csv"), "w", newline="")
            self.meta = csv.writer(self.meta_fh)
            self.meta.writerow(["filename", "altitude_m", "heading_deg", "lat", "lon",
                                "unix_time", "fix_type", "satellites", "low_sat_flag"])
        self.track_fh = open(os.path.join(self.dir, "track.csv"), "w", newline="")
        self.track = csv.writer(self.track_fh)
        self.track.writerow(["t_s", "gps_lat", "gps_lon", "alt_m", "heading", "fix", "sats",
                             "vo_lat", "vo_lon", "fused_lat", "fused_lon",
                             "err_vo_m", "err_fused_m", "gps_dist_m", "vo_matches", "loop_ms"])
        self.fix_fh = open(os.path.join(self.dir, "satellite_fixes.csv"), "w", newline="")
        self.fixes = csv.writer(self.fix_fh)
        self.fixes.writerow(["t_s", "snap_age_s", "matches", "sat_lat", "sat_lon",
                             "gps_lat", "gps_lon", "north_err_m", "east_err_m", "err_m",
                             "accepted", "inliers", "scale_ratio", "rot_err_deg", "reason"])

        self.tel, self.cam, self.und, self.worker = tel, cam, und, worker
        self.t0 = start_time
        self.vo = list(start_gps)
        self.fused = list(start_gps)
        self.prev_gray = None
        self.prev_heading = None
        self.frames_since, self.cum_heading = 0, 0.0
        self.history = collections.deque(maxlen=600)        # (time, gps_lat, gps_lon)
        self.last_gps_1hz = (start_gps[0], start_gps[1])
        self.next_1hz = start_time + 1.0
        self.gps_dist = 0.0
        self.err_vo, self.err_fused = [], []
        self.sat_errs, self.sat_north, self.sat_east = [], [], []
        self.sat_rejected = 0
        self.sat_rej_reasons = collections.Counter()
        self.rej_errs = []
        self.n_frames = self.n_vo_fail = self.n_saved = 0
        self.next_save = start_time
        self.vo_ms = []

    # ---- one camera frame -------------------------------------------------
    def step(self, frame, now):
        tel = self.tel
        t_loop = time.time()
        alt = TRUE_AGL_OVERRIDE_M if TRUE_AGL_OVERRIDE_M is not None else tel.rel_alt
        heading = tel.heading
        gps = (tel.lat, tel.lon)
        self.history.append((now, gps[0], gps[1]))

        if now >= self.next_1hz:
            self.gps_dist += dist_m(self.last_gps_1hz, gps)
            self.last_gps_1hz = gps
            self.next_1hz += 1.0

        if SAVE_FRAMES and now >= self.next_save:
            self.next_save += 1.0 / SAVE_FPS
            if self.next_save < now:
                self.next_save = now + 1.0 / SAVE_FPS
            if shutil.disk_usage(self.dir).free / 1e9 >= MIN_FREE_GB:
                self.n_saved += 1
                name = f"rec_{self.n_saved:06d}.jpg"
                cv2.imwrite(os.path.join(self.frames_dir, name), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                low = int(tel.sats is not None and tel.sats < MIN_SATELLITES)
                self.meta.writerow([name, f"{alt:.2f}", f"{heading:.1f}",
                                    f"{gps[0]:.8f}", f"{gps[1]:.8f}", f"{now:.3f}",
                                    tel.fix_type, tel.sats, low])
                if self.n_saved % 10 == 0:
                    self.meta_fh.flush()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.und is not None:
            gray = self.und.apply(gray, rotated=self.cam.rotate_180)

        matches = 0
        if self.prev_gray is not None:
            t0 = time.time()
            if VO_DOWNSCALE != 1.0:
                a = cv2.resize(self.prev_gray, None, fx=VO_DOWNSCALE, fy=VO_DOWNSCALE,
                               interpolation=cv2.INTER_AREA)
                b = cv2.resize(gray, None, fx=VO_DOWNSCALE, fy=VO_DOWNSCALE,
                               interpolation=cv2.INTER_AREA)
            else:
                a, b = self.prev_gray, gray
            disp = core.estimate_frame_displacement(a, b)
            if disp is not None:
                k = 1.0 / VO_DOWNSCALE
                scale = core.calculate_scale(alt)
                for track in (self.vo, self.fused):
                    track[0], track[1] = core.update_position(
                        track[0], track[1], disp["dx_px"] * k, disp["dy_px"] * k,
                        heading, scale)
                matches = disp["num_matches"]
            else:
                self.n_vo_fail += 1
            self.vo_ms.append((time.time() - t0) * 1000)

            # a finished satellite fix -> compare with the real GPS, then blend into 'fused'
            r_ = self.worker.take() if self.worker else None
            if r_ is not None and r_.get("corr_lat") is not None:
                g_lat, g_lon = nearest_gps(self.history, r_["snap_time"])
                n_err, e_err = ne_error_m(r_["corr_lat"], r_["corr_lon"], g_lat, g_lon)
                err = math.hypot(n_err, e_err)
                ok_fix = bool(r_["accepted"])
                self.fixes.writerow([f"{now - self.t0:.1f}", f"{now - r_['snap_time']:.2f}",
                                     r_["matches"], f"{r_['corr_lat']:.8f}", f"{r_['corr_lon']:.8f}",
                                     f"{g_lat:.8f}", f"{g_lon:.8f}",
                                     f"{n_err:.2f}", f"{e_err:.2f}", f"{err:.2f}",
                                     int(ok_fix), r_["inliers"], f"{r_['scale_ratio']:.3f}",
                                     f"{r_['rot_err_deg']:.1f}", r_["reason"]])
                self.fix_fh.flush()
                if ok_fix:
                    self.sat_errs.append(err)
                    self.sat_north.append(n_err)
                    self.sat_east.append(e_err)
                    self.fused[0] += run.BLEND_WEIGHT * (r_["corr_lat"] - r_["snap_lat"])
                    self.fused[1] += run.BLEND_WEIGHT * (r_["corr_lon"] - r_["snap_lon"])
                    print(f"  [satellite fix USED] {r_['inliers']}/{r_['matches']} agreeing matches, "
                          f"off GPS by {err:.1f} m (N {n_err:+.1f}, E {e_err:+.1f})")
                else:
                    self.sat_rejected += 1
                    self.rej_errs.append(err)
                    self.sat_rej_reasons[re.sub(r"[-+]?\d+(\.\d+)?", "#", r_["reason"])] += 1
                    print(f"  [satellite fix rejected] {r_['reason']} "
                          f"({r_['matches']} matches; would have been {err:.0f} m off)")
            elif r_ is not None:
                self.sat_rejected += 1
                self.sat_rej_reasons[re.sub(r"[-+]?\d+(\.\d+)?", "#", r_["reason"])] += 1
                print(f"  [satellite fix rejected] {r_['reason']} ({r_['matches']} matches)")

            # start a new satellite fix when due (same rule as gps_denied_run.py)
            if self.worker is not None:
                self.cum_heading += abs((heading - self.prev_heading + 180) % 360 - 180)
                self.frames_since += 1
                if (alt >= run.MIN_ALTITUDE_FOR_CORRECTION_M
                        and self.frames_since >= run.MIN_CORRECTION_INTERVAL
                        and (self.cum_heading >= run.ADAPTIVE_HEADING_THRESHOLD_DEG
                             or self.frames_since >= run.SATELLITE_CORRECTION_INTERVAL)):
                    if self.worker.submit(gray.copy(), alt, heading,
                                          self.fused[0], self.fused[1]):
                        self.frames_since, self.cum_heading = 0, 0.0
        self.prev_gray, self.prev_heading = gray, heading

        e_vo = dist_m(self.vo, gps)
        e_fu = dist_m(self.fused, gps)
        self.err_vo.append(e_vo)
        self.err_fused.append(e_fu)
        self.n_frames += 1
        loop_ms = (time.time() - t_loop) * 1000
        self.track.writerow([f"{now - self.t0:.2f}", f"{gps[0]:.8f}", f"{gps[1]:.8f}",
                             f"{alt:.1f}", f"{heading:.0f}", tel.fix_type, tel.sats,
                             f"{self.vo[0]:.8f}", f"{self.vo[1]:.8f}",
                             f"{self.fused[0]:.8f}", f"{self.fused[1]:.8f}",
                             f"{e_vo:.2f}", f"{e_fu:.2f}", f"{self.gps_dist:.1f}",
                             matches, f"{loop_ms:.0f}"])
        if self.n_frames % 25 == 0:
            self.track_fh.flush()
            print(f"  t {now - self.t0:5.0f}s  alt {alt:5.0f} m  flown {self.gps_dist:6.0f} m   "
                  f"error: VO-only {e_vo:6.1f} m   with satellite {e_fu:6.1f} m   "
                  f"VO {self.vo_ms[-1] if self.vo_ms else 0:.0f} ms")

    # ---- end of run -------------------------------------------------------
    def finish(self):
        for fh in (self.track_fh, self.fix_fh):
            fh.close()
        if SAVE_FRAMES:
            self.meta_fh.close()
        dist = self.gps_dist
        lines = [f"Shadow run {self.dir}",
                 f"Frames tracked: {self.n_frames}   VO failures: {self.n_vo_fail}   "
                 f"frames saved: {self.n_saved}",
                 f"Distance flown (GPS): {dist:.0f} m   duration {time.time() - self.t0:.0f} s"]

        def block(name, errs):
            if not errs:
                return
            pct = 100.0 * errs[-1] / dist if dist > 0 else float("nan")
            lines.append(f"{name:<22} final {errs[-1]:7.1f} m ({pct:4.1f}% of distance)   "
                         f"mean {sum(errs)/len(errs):6.1f}   max {max(errs):6.1f}   "
                         f"95th pct {percentile(errs, 95):6.1f}")
        block("VO only", self.err_vo)
        block("VO + satellite", self.err_fused)
        if self.sat_errs:
            n_med = statistics.median(self.sat_north)
            e_med = statistics.median(self.sat_east)
            lines.append(f"Satellite fixes USED: {len(self.sat_errs)}   median off GPS "
                         f"{statistics.median(self.sat_errs):.1f} m   "
                         f"typical offset (bias): N {n_med:+.1f} m, E {e_med:+.1f} m")
        elif self.worker is not None:
            lines.append("Satellite fixes USED: none")
        if self.worker is not None and self.sat_rejected:
            lines.append(f"Satellite fixes rejected: {self.sat_rejected}   "
                         f"(median would-have-been error {statistics.median(self.rej_errs):.0f} m)"
                         if self.rej_errs else f"Satellite fixes rejected: {self.sat_rejected}")
            lines.append("  reasons: " + ", ".join(f"{k} x{v}" for k, v in
                                                   self.sat_rej_reasons.most_common()))
        if self.vo_ms:
            lines.append(f"VO time per frame: mean {sum(self.vo_ms)/len(self.vo_ms):.0f} ms "
                         f"(budget {1000.0/CAMERA_FPS:.0f} ms)")
        text = "\n".join(lines)
        with open(os.path.join(self.dir, "summary.txt"), "w") as f:
            f.write(text + "\n")
        print("\n" + "=" * 60 + "\n" + text + "\n" + "=" * 60)
        print(f"Saved in {self.dir}/   (python3 shadow_plot.py {self.dir})")
        # build the comparison picture right away (GPS path vs VO + satellite path on the map)
        try:
            import subprocess
            here = os.path.dirname(os.path.abspath(__file__))
            r = subprocess.run([sys.executable, os.path.join(here, "shadow_plot.py"), self.dir],
                               capture_output=True, text=True, timeout=120)
            subprocess.run([sys.executable, os.path.join(here, "shadow_osm_map.py"), self.dir],
                           capture_output=True, text=True, timeout=60)
            if os.path.exists(os.path.join(self.dir, "osm_map.html")):
                print(f"OPENSTREETMAP PAGE: {self.dir}/osm_map.html  (copy to your PC, open in a browser)")
            if os.path.exists(os.path.join(self.dir, "shadow_map.png")):
                print(f"MAP PICTURE: {self.dir}/shadow_map.png")
            else:
                print("Map picture not made:", (r.stdout + r.stderr).strip()[-300:])
        except Exception as e:                           # noqa: BLE001
            print(f"Map picture not made ({e}) - run: python3 shadow_plot.py {self.dir}")


# =============================================================
# Main
# =============================================================

def monitor():
    """Show the RC channels so you can find which one your switch moves (props OFF)."""
    tel = Telemetry(connect())
    print("Flip the switch. Showing channels 1-16 (Ctrl+C to quit).\n")
    last = None
    try:
        while True:
            tel.poll()
            if tel.all_rc and tel.all_rc != last:
                last = dict(tel.all_rc)
                print("  " + "  ".join(f"{i}:{v}" for i, v in sorted(last.items())))
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass


def main():
    global ENABLE_SATELLITE, START_MODE
    if "monitor" in sys.argv:
        monitor()
        return
    if "--now" in sys.argv:
        START_MODE = "now"
    elif "--airborne" in sys.argv:
        START_MODE = "airborne"
    if "--no-satellite" in sys.argv:
        ENABLE_SATELLITE = False

    print(f"Camera constants: scale {core.SCALE_CORRECTION_FACTOR}, "
          f"rotation {core.CAMERA_MOUNTING_ROTATION_OFFSET_DEG:.1f} deg "
          f"(camera_orientation: {camera_orientation.name()}), flip {core.FLIP_Y_AXIS}")

    reference_index = None
    if ENABLE_SATELLITE:
        try:
            print("Loading satellite reference index...")
            reference_index = core.load_reference_index()
        except Exception as e:                       # noqa: BLE001
            print(f"WARNING: no satellite reference ({e}) - running VO only")
    worker = run.CorrectionWorker(reference_index) if reference_index is not None else None

    from lens_undistort import load_undistorter
    und = load_undistorter()
    if und is not None:
        core.CAMERA_HORIZONTAL_FOV_DEG = und.hfov_deg
        print(f"Lens calibration loaded: horizontal FOV {und.hfov_deg:.1f} deg")
    else:
        print("Using raw, distorted frames (undistortion off or no camera_calibration.npz).")

    tel = Telemetry(connect())
    from pi_camera import PiCamera
    cam = PiCamera(CAMERA_SIZE, fps=CAMERA_FPS)
    if not hasattr(cam, "rotate_180"):
        cam.stop()
        sys.exit("STOP: your pi_camera.py is an OLD version (it cannot turn frames 180 deg, so the "
                 "rotation constants would be wrong). Replace ~/Py/pi_camera.py with the newest one, "
                 "then start again.")

    if und is not None and "rotated" not in inspect.signature(und.apply).parameters:
        cam.stop()
        sys.exit("STOP: your lens_undistort.py is an OLD version (no 'rotated' option). "
                 "Replace ~/Py/lens_undistort.py with the newest one, then start again.")

    os.makedirs(LOG_ROOT, exist_ok=True)
    current = None
    low_since = None
    last_status = 0.0
    need_switch_off = False          # after a run ends for another reason, the switch must go OFF first
    step_errors = 0
    if START_MODE == "switch":
        how = (f"flip the switch on RC channel {RC_CHANNEL} ON (above {RC_ON_ABOVE}) when the drone is "
               f"at least {SWITCH_MIN_ALT_M:.0f} m high; flip it OFF to stop")
    elif START_MODE == "airborne":
        how = f"starts by itself when armed and above {START_ALT_M:.0f} m"
    else:
        how = "starts immediately"
    print(f"\nShadow mode ready - sending NOTHING to the Pixhawk.\nStart: {how}.\nCtrl+C to stop.\n")

    def finish_run():
        nonlocal current
        while worker is not None and worker.busy:
            time.sleep(0.05)
        current.finish()
        current = None

    try:
        while True:
            tel.poll()
            frame = cam.capture_array()
            now = time.time()
            tel.poll()
            sw = tel.switch()

            if current is None:
                if need_switch_off and sw is False:
                    need_switch_off = False
                ok = tel.fresh() and tel.good_gps()
                if START_MODE == "switch":
                    go = (ok and sw is True and not need_switch_off
                          and tel.rel_alt >= SWITCH_MIN_ALT_M)
                elif START_MODE == "airborne":
                    go = ok and tel.armed and tel.rel_alt >= START_ALT_M
                else:
                    go = tel.fresh() and tel.lat is not None     # bench test: GPS quality not required
                if go:
                    current = Run(tel, cam, und, worker, (tel.lat, tel.lon), now)
                    low_since = None
                    print(f">>> TRACKING started at {tel.lat:.6f}, {tel.lon:.6f}, "
                          f"{tel.rel_alt:.0f} m  -> {current.dir}/")
                elif now - last_status > 2.0:
                    last_status = now
                    extra = ""
                    if START_MODE == "switch":
                        why = []
                        if sw is not True:
                            why.append(f"switch ch{RC_CHANNEL}={tel.rc_pwm} (needs > {RC_ON_ABOVE})")
                        if need_switch_off:
                            why.append("flip the switch OFF first")
                        if tel.rel_alt is not None and tel.rel_alt < SWITCH_MIN_ALT_M:
                            why.append(f"height {tel.rel_alt:.0f} m < {SWITCH_MIN_ALT_M:.0f} m")
                        if not ok:
                            why.append("GPS/telemetry not good yet")
                        extra = "  " + "; ".join(why)
                    elif not ok:
                        extra = f"  (GPS not good: needs fix>={MIN_FIX_TYPE} and sats>={MIN_SATELLITES})"
                    print(f"  waiting ({START_MODE}): armed={tel.armed}  alt={tel.rel_alt}  "
                          f"fix={tel.fix_type} sats={tel.sats}  telemetry_ok={tel.fresh()}{extra}")
                continue

            if not tel.fresh():
                continue                                # skip frames with stale telemetry
            try:
                current.step(frame, now)
                step_errors = 0
            except Exception as e:                       # noqa: BLE001
                # one bad frame must never end the run or lose the data already logged
                step_errors += 1
                print(f"  [frame error {step_errors}] {type(e).__name__}: {e}")
                if step_errors >= 20:
                    print("<<< 20 frame errors in a row - finishing the run")
                    finish_run()
                    step_errors = 0
                    need_switch_off = (START_MODE == "switch")
                    if START_MODE == "now":
                        print("Stopping: nothing is being tracked, fix the errors above.")
                        break
                continue

            # when does a run end?
            alt = tel.rel_alt
            if START_MODE == "switch" and sw is False:
                print("<<< Switch OFF - finishing the run")
                finish_run()
                continue
            if START_MODE != "now":
                if alt < LAND_BELOW_M:
                    low_since = low_since or now
                else:
                    low_since = None
                landed = (not tel.armed or
                          (low_since is not None and now - low_since >= LAND_HOLD_S))
                if landed:
                    print("<<< Landed / disarmed - finishing the run")
                    finish_run()
                    need_switch_off = (START_MODE == "switch")
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        if current is not None:
            while worker is not None and worker.busy:
                time.sleep(0.05)
            current.finish()
        cam.stop()


if __name__ == "__main__":
    main()
