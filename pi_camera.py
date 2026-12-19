"""
pi_camera.py  -  camera access through rpicam-vid (no Picamera2 needed)
=============================================================
Starts the `rpicam-vid` program (part of rpicam-apps, which is already installed
and working on your Pi) and reads raw frames from it. A background thread keeps
only the NEWEST frame, so every capture_array() call returns a fresh image and
a slow consumer never sees stale frames.

    cam = PiCamera((1920, 1200), fps=10)
    frame = cam.capture_array()      # BGR image, shape (1200, 1920, 3), like OpenCV
    cam.stop()

Start-up is retried a few times, and if it still fails the error message includes
what rpicam-vid itself reported (the real reason), not just "no frame".
The camera process is also tied to this program: if this program dies or is
killed, the camera process is stopped too, so it can't be left running and
blocking the next start.
"""

import atexit
import collections
import ctypes
import signal
import subprocess
import threading
import time

import cv2
import numpy as np


def _die_with_parent():
    """Runs in the child before exec: ask Linux to stop it when we exit."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:                                # noqa: BLE001
        pass


def running_camera_processes():
    """Lines describing any rpicam/libcamera programs already running."""
    try:
        out = subprocess.run(["pgrep", "-a", "-f", "rpicam|libcamera"],
                             capture_output=True, text=True).stdout
        return [l for l in out.splitlines() if "pgrep" not in l]
    except Exception:                                # noqa: BLE001
        return []


class PiCamera:
    def __init__(self, size=(1920, 1200), fps=10.0, extra_args=None,
                 attempts=3, first_frame_timeout=12.0, rotate_180=None):
        # rotate_180=None -> use the setting in camera_orientation.py
        if rotate_180 is None:
            import camera_orientation
            rotate_180 = camera_orientation.ROTATE_180
        self.rotate_180 = bool(rotate_180)
        self.w, self.h = size
        if self.w % 2 or self.h % 2:
            raise ValueError("width and height must be even")
        self.frame_bytes = self.w * self.h * 3 // 2
        self._cmd = ["rpicam-vid", "-n", "-t", "0",
                     "--width", str(self.w), "--height", str(self.h),
                     "--framerate", str(fps),
                     "--codec", "yuv420", "-o", "-"] + list(extra_args or [])
        self.proc = None
        atexit.register(self.stop)

        last_problem = ""
        for attempt in range(1, attempts + 1):
            others = running_camera_processes()
            if others:
                print("WARNING: other camera programs are running and may be holding "
                      "the camera:\n  " + "\n  ".join(others))
            self._start_process()
            if self._wait_for_frame(timeout=first_frame_timeout) is not None:
                return
            last_problem = self._problem_text()
            print(f"Camera start attempt {attempt}/{attempts} failed: {last_problem}")
            self._stop_process()
            time.sleep(2.0)
        raise RuntimeError(
            "Could not start the camera after "
            f"{attempts} attempts. rpicam-vid said:\n{last_problem}\n"
            "Checks: close any other camera program (rpicam-hello, camera_preview.py, "
            "another recorder), then run 'pgrep -a rpicam' - it should print nothing; "
            "try 'rpicam-hello -t 3000'; reseat the camera ribbon cable.")

    # ---- process handling -------------------------------------------------

    def _start_process(self):
        self._cond = threading.Condition()
        self._latest = None
        self._seq = 0
        self._last_returned = 0
        self._error = None
        self._stop = False
        self._stderr_tail = collections.deque(maxlen=15)
        self.proc = subprocess.Popen(
            self._cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0, preexec_fn=_die_with_parent)
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._stderr_reader, args=(self.proc,), daemon=True).start()

    def _problem_text(self):
        exit_code = self.proc.poll() if self.proc else None
        lines = list(self._stderr_tail)
        text = "\n".join(lines) if lines else "(no message from rpicam-vid)"
        if exit_code is not None:
            text = f"[rpicam-vid exited with code {exit_code}]\n" + text
        elif self._error:
            text = f"[{self._error}]\n" + text
        else:
            text = "[no frame arrived in time]\n" + text
        return text

    def _stderr_reader(self, proc):
        try:
            for raw in iter(proc.stderr.readline, b""):
                line = raw.decode(errors="replace").strip()
                if line:
                    self._stderr_tail.append(line)
        except Exception:                            # noqa: BLE001
            pass

    def _read_exact(self, proc, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = proc.stdout.read(n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return bytes(buf)

    def _reader(self, proc):
        try:
            while not self._stop:
                data = self._read_exact(proc, self.frame_bytes)
                if data is None:
                    self._error = "rpicam-vid stopped sending data"
                    break
                with self._cond:
                    self._latest = data
                    self._seq += 1
                    self._cond.notify_all()
        except Exception as e:                       # noqa: BLE001
            self._error = str(e)
        finally:
            with self._cond:
                self._cond.notify_all()

    def _wait_for_frame(self, timeout):
        end = time.time() + timeout
        with self._cond:
            while self._seq == self._last_returned:
                if self._error or self._stop:
                    return None
                left = end - time.time()
                if left <= 0:
                    return None
                self._cond.wait(left)
            self._last_returned = self._seq
            return self._latest

    # ---- public -----------------------------------------------------------

    def capture_array(self, timeout=5.0):
        """Returns the next NEW frame as a BGR image."""
        data = self._wait_for_frame(timeout)
        if data is None:
            raise RuntimeError("Camera stopped delivering frames:\n" + self._problem_text())
        yuv = np.frombuffer(data, dtype=np.uint8).reshape(self.h * 3 // 2, self.w)
        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        if self.rotate_180:
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        return bgr

    def _stop_process(self):
        self._stop = True
        p = self.proc
        if p is None:
            return
        try:
            p.terminate()
            p.wait(timeout=3)
        except Exception:                            # noqa: BLE001
            try:
                p.kill()
                p.wait(timeout=2)
            except Exception:                        # noqa: BLE001
                pass

    def stop(self):
        self._stop_process()
