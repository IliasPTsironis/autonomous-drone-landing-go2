"""AI deck camera + WiFi streaming model (step 3).

Two independent parts:

1. ImageDegrader - turns the clean MuJoCo render into what the HM01B0 would deliver:
   motion blur from the drone's angular (and linear) velocity during the exposure,
   exposure/gain changes, shot + read noise, 8-bit quantisation, optional JPEG.

2. StreamPipeline - WHEN frames are captured and WHEN they reach the PC.
   The GAP8 streamer grabs the next frame only after the previous one has been sent
   ("fresh frame" policy), so the frame rate is set by the transfer time, and the latency
   is random. Every frame carries its CAPTURE time stamp, which the tracker must use
   (step 7: delayed measurements).

Defaults are deliberately pessimistic-realistic for the WiFi streamer (users report ~8 Hz
for a single streamer, and WiFi latency that is "larger and very random"); the
Monte Carlo sweeps them.
"""
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class CameraParams:
    width: int = 324
    height: int = 244
    fovy_deg: float = 71.0          # set from drone_sim's camera definition
    exposure_s: float = 0.010       # indoor exposure time [EST], randomise 0.005-0.02
    read_noise: float = 2.5         # DN (8-bit) [EST]
    full_well_dn: float = 255.0     # signal at which shot noise variance = signal (gain 1 e-/DN scale)
    shot_gain: float = 0.6          # DN per "electron" -> shot-noise strength [EST]
    gain_jitter: float = 0.15       # auto-exposure brightness wander (relative) [EST]
    jpeg_quality: int = 0           # 0 = raw streaming, else JPEG quality


@dataclass
class StreamParams:
    transfer_s: float = 0.110       # time to send one raw frame over WiFi -> ~9 fps
    transfer_jitter: float = 0.4    # relative std of the transfer time (lognormal)
    extra_latency_s: float = 0.015  # host-side decoding / queueing
    drop_prob: float = 0.03         # frame lost
    burst_prob: float = 0.005       # per frame: start of a WiFi stall
    burst_s: float = 0.4            # stall length


class ImageDegrader:
    def __init__(self, cam: CameraParams, rng: np.random.Generator):
        self.c = cam
        self.rng = rng
        self.f_px = 0.5 * cam.height / np.tan(np.radians(cam.fovy_deg) / 2)
        self.gain = 1.0

    def blur_vector(self, omega_cam, v_cam=np.zeros(3), depth=1.0):
        """Image displacement [px] of the image centre during the exposure.
        omega_cam, v_cam in the CAMERA frame (x right, y down, z forward)."""
        T, f = self.c.exposure_s, self.f_px
        # rotation about x/y moves the whole image; about z rotates it (use the radius of a typical feature)
        dx = f * (omega_cam[1] - v_cam[0] / depth) * T
        dy = f * (-omega_cam[0] - v_cam[1] / depth) * T
        r_typ = 0.3 * self.c.height
        dz = abs(omega_cam[2]) * r_typ * T
        return np.array([dx, dy]), dz

    @staticmethod
    def _line_kernel(d):
        L = int(np.ceil(np.hypot(*d)))
        if L < 1:
            return None
        k = np.zeros((2 * L + 1, 2 * L + 1), np.float32)
        c = np.array([L, L], float)
        for s in np.linspace(-0.5, 0.5, 4 * L + 1):
            x, y = c + s * d
            k[int(round(y)), int(round(x))] += 1
        return k / k.sum()

    def __call__(self, img, omega_cam, v_cam=np.zeros(3), depth=1.0):
        c, rng = self.c, self.rng
        im = img.astype(np.float32)
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        d, dz = self.blur_vector(omega_cam, v_cam, depth)
        if dz > 0.5:   # rotational blur ~ linear blur of comparable length, random direction
            ang = rng.uniform(0, np.pi)
            d = d + dz * np.array([np.cos(ang), np.sin(ang)])
        k = self._line_kernel(d)
        if k is not None:
            im = cv2.filter2D(im, -1, k, borderType=cv2.BORDER_REPLICATE)
        # auto-exposure keeps the mean brightness (slow wander); a SHORTER exposure in the same light
        # needs more analog gain, i.e. more noise: noise std scales with sqrt(10 ms / exposure)
        self.gain = float(np.clip(self.gain + rng.normal(0, 0.03), 1 - c.gain_jitter, 1 + c.gain_jitter))
        im = im * self.gain
        k_noise = np.sqrt(0.010 / c.exposure_s)
        sig = k_noise * np.sqrt(np.maximum(im, 0) * c.shot_gain + c.read_noise ** 2)
        im = im + rng.normal(size=im.shape).astype(np.float32) * sig
        out = np.clip(np.round(im), 0, 255).astype(np.uint8)
        if c.jpeg_quality:
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(c.jpeg_quality)])
            out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        return out


class StreamPipeline:
    """Call `tick(t)` every simulation step.
    - returns 'capture' when a new exposure should be rendered NOW (render at time t),
    - `deliver(t)` returns the frames (capture_time, payload) whose arrival time has passed."""

    def __init__(self, sp: StreamParams, rng: np.random.Generator):
        self.s = sp
        self.rng = rng
        self.busy_until = 0.0
        self.in_flight = []        # (arrival_time, capture_time, payload)
        self.n_captured = self.n_dropped = 0

    def tick(self, t):
        if t + 1e-9 < self.busy_until:
            return False
        s = self.s
        tr = s.transfer_s * float(np.exp(self.rng.normal(0, s.transfer_jitter) - 0.5 * s.transfer_jitter ** 2))
        if self.rng.random() < s.burst_prob:
            tr += s.burst_s
        self.busy_until = t + tr
        self._pending = (t, t + tr + s.extra_latency_s, self.rng.random() < s.drop_prob)
        self.n_captured += 1
        return True

    def submit(self, payload):
        """Attach the rendered/degraded image (or the detection made from it) to the frame just captured."""
        t_cap, t_arr, dropped = self._pending
        if dropped:
            self.n_dropped += 1
            return
        self.in_flight.append((t_arr, t_cap, payload))

    def deliver(self, t):
        ready = [x for x in self.in_flight if x[0] <= t + 1e-9]
        self.in_flight = [x for x in self.in_flight if x[0] > t + 1e-9]
        return [(t_cap, payload, t_arr) for (t_arr, t_cap, payload) in sorted(ready)]


def body_to_camera(omega_body, tilt_deg):
    """Body (x fwd, y left, z up) -> camera (x right, y down, z optical axis) for a camera
    looking down and pitched `tilt_deg` forward (0 = straight down)."""
    a = np.radians(tilt_deg)
    # straight down: cam_x = -body_y, cam_y = -body_x, cam_z = -body_z ; then rotate about cam_x by a
    R0 = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return Rx @ R0 @ omega_body
