"""Diagnostic video overlay: where does the landing struggle? (run_sim.py --video x.mp4 --video-diag "title")
Bottom: true and believed height over the last 30 s. Top right: drone camera, marker status with a lost-timer.
After touchdown: where on the pad the drone landed (5 cm success square)."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_D = "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf"
F = lambda s, b=False: ImageFont.truetype(_D % ("-Bold" if b else ""), s)
F15, F17, B17, B20, B24 = F(15), F(17), F(17, 1), F(20, 1), F(24, 1)
WHITE, GREY, GREEN, RED, AMBER, BLUE = (255, 255, 255), (185, 185, 185), (110, 230, 140), (255, 105, 95), (255, 195, 80), (110, 185, 255)
NAMES = {"TAKEOFF": "Απογείωση", "FREE": "Ελεύθερη πτήση", "SCAN": "Αναζήτηση", "APPROACH": "Προσέγγιση (CNN)",
         "REACQUIRE": "Ξαναψάχνει το marker", "TRACK": "Παρακολούθηση", "BLIND": "Τελική κάθοδος",
         "GOAROUND": "Ματαίωση, ξανά πάνω", "LANDED": "Προσγείωση"}
SPEED = {"FREE": 6, "TAKEOFF": 1, "SCAN": 3, "APPROACH": 3, "TRACK": 3, "REACQUIRE": 3}
gr = lambda x, n=1: f"{x:.{n}f}".replace(".", ",")


class Diag:
    def __init__(self, title):
        self.title, self.T, self.Z, self.E = title, [], [], []
        self.t_first, self.n_lost = None, 0

    @staticmethod
    def speed(state):
        return SPEED.get(state, 1)

    def draw(self, frame, t, state, z_true, z_est, lost_s, seen, n_lost, inset, hit, td):
        """hit: None | (u, v, ok) of a fresh detector hit; td: None | (x_fwd, y_left) cm at touchdown."""
        H, W = frame.shape[:2]
        if state != "LANDED":
            self.T.append(t); self.Z.append(z_true); self.E.append(z_est)
        if seen and self.t_first is None:
            self.t_first = t
        iw, ih = 432, 325
        x0 = W - iw - 16
        if inset is not None:
            frame[16:16 + ih, x0:x0 + iw] = cv2.resize(inset, (iw, ih), interpolation=cv2.INTER_AREA)
        ph = 190
        for a, b, c, d in ((16, 16, 470, 142), (x0, 16 + ih, W - 16, 16 + ih + 36), (16, H - ph - 16, 640, H - 16)):
            frame[b:d, a:c] = (frame[b:d, a:c] * 0.28).astype(np.uint8)
        if td is not None:
            frame[H - 306:H - 16, W - 306:W - 16] = (frame[H - 306:H - 16, W - 306:W - 16] * 0.2).astype(np.uint8)
        img = Image.fromarray(frame); d = ImageDraw.Draw(img)
        d.text((28, 24), self.title, font=B20, fill=AMBER)
        col = RED if state in ("REACQUIRE", "GOAROUND") else GREEN
        d.text((28, 54), "▶ " + NAMES.get(state, state), font=B24, fill=col)
        sp = self.speed(state)
        d.text((28, 88), f"χρόνος {gr(t)} s" + (f"   (βίντεο ×{sp})" if sp > 1 else ""), font=F17, fill=WHITE)
        since = "–" if self.t_first is None else gr((self.T[-1] if state == "LANDED" else t) - self.t_first) + " s"
        d.text((28, 112), f"από τον εντοπισμό: {since}    απώλειες marker: {n_lost}", font=F17, fill=GREY)
        # marker / detector line under the camera picture
        y = 16 + ih + 8
        if state == "LANDED":
            d.text((x0 + 10, y), "Κινητήρες σβηστοί", font=B17, fill=GREY)
        elif state in ("TAKEOFF", "FREE"):
            d.text((x0 + 10, y), "Κάμερα: δεν ψάχνει ακόμα", font=B17, fill=GREY)
        elif hit is not None:
            d.text((x0 + 10, y), "CNN: σωστός στόχος" if hit[2] else "CNN: ΛΑΘΟΣ στόχος, δεν είναι το GO2", font=B17,
                   fill=GREEN if hit[2] else RED)
        elif not np.isfinite(lost_s) or lost_s > 30:
            d.text((x0 + 10, y), "ArUco: δεν έχει βρεθεί", font=B17, fill=GREY)
        elif lost_s < 0.35:
            d.text((x0 + 10, y), "ArUco: το βλέπει", font=B17, fill=GREEN)
        else:
            d.text((x0 + 10, y), f"ArUco: ΧΑΜΕΝΟ εδώ και {gr(lost_s)} s", font=B17, fill=RED)
        # height chart
        cx0, cy0, cx1, cy1 = 66, H - ph + 26, 626, H - 30
        T, Z, E = np.array(self.T), np.array(self.Z), np.array(self.E)
        t1 = max(30.0, T[-1]); m = T >= t1 - 30
        top = max(2.6, float(np.max(np.r_[Z[m], E[m]])) + 0.1); lo = min(0.0, float(np.min(np.r_[Z[m], E[m]])) - 0.05)
        X = lambda q: cx0 + (q - (t1 - 30)) / 30 * (cx1 - cx0)
        Y = lambda q: cy1 - (q - lo) / (top - lo) * (cy1 - cy0)
        for g in (0, 1, 2):
            d.line([(cx0, Y(g)), (cx1, Y(g))], fill=(90, 90, 90)); d.text((28, Y(g) - 9), f"{g} m", font=F15, fill=GREY)
        if m.sum() > 1:
            d.line(list(zip(X(T[m]), Y(E[m]))), fill=AMBER, width=3); d.line(list(zip(X(T[m]), Y(Z[m]))), fill=BLUE, width=3)
        e = 100 * (E[-1] - Z[-1])
        d.text((28, H - ph - 10), "Ύψος:", font=B17, fill=WHITE); d.text((92, H - ph - 10), "πραγματικό", font=B17, fill=BLUE)
        d.text((212, H - ph - 10), "αυτό που νομίζει", font=B17, fill=AMBER)
        d.text((392, H - ph - 10), f"σφάλμα {abs(e):.0f} cm", font=B17, fill=RED if abs(e) > 30 else WHITE)
        # touchdown map
        if td is not None:
            c, s = (W - 161, H - 150), 8.2                   # px per cm; forward = up
            ok = max(abs(td[0]), abs(td[1])) < 5
            d.text((W - 294, H - 300), "Σημείο επαφής", font=B17, fill=WHITE)
            d.rectangle([c[0] - 14 * s, c[1] - 14 * s + 8, c[0] + 14 * s, c[1] + 14 * s + 8], outline=GREY)
            c = (c[0], c[1] + 8)
            d.rectangle([c[0] - 5 * s, c[1] - 5 * s, c[0] + 5 * s, c[1] + 5 * s], outline=GREEN, width=2)
            p = (c[0] - td[1] * s, c[1] - td[0] * s)
            d.ellipse([p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8], fill=GREEN if ok else RED)
            d.text((c[0] - 14 * s + 6, c[1] - 14 * s + 4), "εμπρός ↑", font=F15, fill=GREY)
            d.text((c[0] - 14 * s + 6, c[1] + 14 * s - 22), f"{gr(abs(td[0]))} cm {'μπροστά' if td[0] > 0 else 'πίσω'}"
                   + (": μέσα" if ok else ": ΕΚΤΟΣ 5 cm"), font=F15, fill=GREEN if ok else RED)
        frame[:] = np.asarray(img)
