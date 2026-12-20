"""Overlay for the run_sim.py video (for presentations).
Top left: live values. Top right: drone camera + flight phase. Bottom right: simulated real-world conditions.
Greek text is drawn with PIL (cv2.putText has no Greek glyphs)."""
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

_DIR = "/usr/share/fonts/truetype/dejavu/"
F_REG = ImageFont.truetype(_DIR + "DejaVuSans.ttf", 17)
F_BOLD = ImageFont.truetype(_DIR + "DejaVuSans-Bold.ttf", 17)
F_HEAD = ImageFont.truetype(_DIR + "DejaVuSans-Bold.ttf", 14)
F_BIG = ImageFont.truetype(_DIR + "DejaVuSans-Bold.ttf", 26)

PHASES = ["Απογείωση", "Ελεύθερη πτήση", "Αναζήτηση", "Προσέγγιση", "Παρακολούθηση", "Τελική κάθοδος", "Προσγείωση"]
STATE_TO_PHASE = {"TAKEOFF": 0, "FREE": 1, "SCAN": 2, "APPROACH": 3, "REACQUIRE": 3,
                  "TRACK": 4, "BLIND": 5, "GOAROUND": 4, "LANDED": 6}   # other states keep the last phase

WHITE, GREY, DIM, GREEN = (255, 255, 255), (175, 175, 175), (120, 120, 120), (110, 230, 140)
M, PAD, LH = 16, 12, 25          # margin, box padding, line height (px)


def conditions(args):
    """One-word list of the real-world effects simulated in this run."""
    c = []
    if args.dynamics == "cf" and args.wind > 0:
        c.append(f"Ριπές ανέμου {args.wind:.1f} m/s".replace(".", ","))
    if args.camera == "realistic":
        c += ["Θόλωμα κίνησης", "Θόρυβος εικόνας", f"WiFi ~{1 / args.cam_transfer:.0f} fps",
              "Καθυστέρηση εικόνας", "Απώλειες καρέ"]
    if args.go2_recording:
        c.append("Τραχύ έδαφος ≤ 10 cm")
    c.append("Κινούμενο GO2")
    return c


def _shade(frame, x0, y0, x1, y1, k=0.35):
    r = frame[max(y0, 0):y1, max(x0, 0):x1]
    r[:] = (r * k).astype(np.uint8)


class Overlay:
    def __init__(self, conds, inset_w=360):
        self.conds, self.inset_w = conds, inset_w
        self.idx, self.prev, self.v = 0, None, 0.0

    def draw(self, frame, t, state, drone_pos, drone_R, go2_speed, go2_tilt, pad_p,
             offset_cm=None, inset=None, speed=1.0):
        H, W = frame.shape[:2]
        if self.prev is not None and t > self.prev[0]:
            v = float(np.linalg.norm(drone_pos - self.prev[1])) / (t - self.prev[0])
            self.v = 0.7 * self.v + 0.3 * v
        self.prev = (t, np.array(drone_pos, float))
        self.idx = STATE_TO_PHASE.get(state, self.idx)

        if inset is not None:
            ih = int(round(inset.shape[0] * self.inset_w / inset.shape[1]))
            frame[M:M + ih, W - M - self.inset_w:W - M] = cv2.resize(inset, (self.inset_w, ih),
                                                                     interpolation=cv2.INTER_AREA)
        tilt_d = float(np.degrees(np.arccos(np.clip(drone_R[2, 2], -1.0, 1.0))))
        dist = float(np.linalg.norm(np.asarray(drone_pos)[:2] - np.asarray(pad_p)[:2]))
        rows = [("Χρόνος", f"{t:.1f} s"),
                ("Ύψος drone", f"{drone_pos[2]:.2f} m"),
                ("Ταχύτητα drone", f"{self.v:.2f} m/s"),
                ("Κλίση drone", f"{tilt_d:.1f}°"),
                ("Απόσταση από GO2", f"{dist:.2f} m"),
                ("Ταχύτητα GO2", f"{go2_speed:.2f} m/s"),
                ("Κλίση πλάτης GO2", f"{go2_tilt:.1f}°"),
                ("Απόκλιση από κέντρο", "–" if offset_cm is None else f"{offset_cm:.1f} cm")]
        rows = [(a, b.replace(".", ",")) for a, b in rows]
        sw = 310
        sbox = (M, M, M + sw, M + 2 * PAD + LH * len(rows) - 6)
        pw = 215
        px1 = W - M - self.inset_w - 10
        pbox = (px1 - pw, M, px1, M + 2 * PAD + 20 + LH * len(PHASES) - 6)
        cw = 250
        cbox = (W - M - cw, H - M - (2 * PAD + 20 + LH * len(self.conds) - 6), W - M, H - M)
        for b in (sbox, pbox, cbox):
            _shade(frame, *b)
        if speed != 1:
            _shade(frame, M, H - M - 46, M + 74, H - M)

        img = Image.fromarray(frame)
        d = ImageDraw.Draw(img)
        y = sbox[1] + PAD
        for a, b in rows:
            d.text((sbox[0] + PAD, y), a, font=F_REG, fill=GREY)
            d.text((sbox[2] - PAD - d.textlength(b, font=F_BOLD), y), b, font=F_BOLD, fill=WHITE)
            y += LH
        d.text((pbox[0] + PAD, pbox[1] + PAD - 2), "ΦΑΣΗ", font=F_HEAD, fill=DIM)
        y = pbox[1] + PAD + 20
        for i, name in enumerate(PHASES):
            if i < self.idx:
                d.text((pbox[0] + PAD, y), "✓ " + name, font=F_REG, fill=GREY)
            elif i == self.idx:
                d.text((pbox[0] + PAD, y), "▶ " + name, font=F_BOLD, fill=GREEN)
            else:
                d.text((pbox[0] + PAD, y), "   " + name, font=F_REG, fill=DIM)
            y += LH
        d.text((cbox[0] + PAD, cbox[1] + PAD - 2), "ΡΕΑΛΙΣΤΙΚΕΣ ΣΥΝΘΗΚΕΣ", font=F_HEAD, fill=DIM)
        y = cbox[1] + PAD + 20
        for s in self.conds:
            d.text((cbox[0] + PAD, y), s, font=F_REG, fill=WHITE)
            y += LH
        if speed != 1:
            d.text((M + 12, H - M - 38), f"×{speed:g}", font=F_BIG, fill=WHITE)
        frame[:] = np.asarray(img)
