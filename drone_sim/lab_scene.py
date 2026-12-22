"""Lab look for drone_sim: other floors, lighting, and chairs / tables / people around the arena.

Only the PICTURES change: every added geom has no contacts. Used by test_cnn_lab.py (detector
robustness), gen_dataset_lab.py (training images) and run_sim.py --lab.

  decorate = lab_decorator(rng, floor="wood", light="dim", objects="around")
  model = build_model(menagerie, boxes=..., decorate=decorate)
"""
import os
import tempfile

import cv2
import mujoco
import numpy as np

BOX, CYL, CAP, SPH = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER,
                      mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE)
FLOORS_TRAIN = ("plain", "tiles", "carpet", "stripes", "bricks", "patches", "blots", "lines")   # training images
FLOORS_TEST = ("wood", "terrazzo", "hex")                       # never seen in training
LIGHTS = ("normal", "dim", "dark", "bright", "side")


# ------------------------------------------------------------------ floor pictures (1 m x 1 m)
def _noise(rng, n, cell):
    k = max(2, n // cell)
    return cv2.resize(rng.random((k, k)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)


def floor_texture(kind, rng, n=512):
    a, b = np.sort(rng.uniform(0.15, 0.9, 2))
    y, x = np.mgrid[0:n, 0:n] / n
    if kind == "plain":
        g = np.full((n, n), rng.uniform(0.2, 0.85)) + 0.04 * (_noise(rng, n, 8) - 0.5)
    elif kind == "tiles":
        k = int(rng.integers(2, 5)); w = rng.uniform(0.01, 0.03)
        g = b + 0.10 * (rng.random((k, k))[(y * k).astype(int), (x * k).astype(int)] - 0.5)
        g = np.where(((x * k) % 1 < w * k) | ((y * k) % 1 < w * k), a, g)
    elif kind == "carpet":
        g = 0.5 * (a + b) + 0.35 * (_noise(rng, n, 4) - 0.5) + 0.25 * (_noise(rng, n, 64) - 0.5)
    elif kind == "stripes":
        g = np.where((x * rng.integers(2, 7)) % 1 < 0.5, a, b)
    elif kind == "bricks":
        k = int(rng.integers(4, 9)); r = (y * k).astype(int); u = (x * k / 2 + 0.5 * (r % 2)) % (k / 2)
        g = b + 0.25 * (rng.random((k, k))[r, u.astype(int)] - 0.5)
        g = np.where((u % 1 < 0.04) | ((y * k) % 1 < 0.08), a, g)
    elif kind == "patches":                                      # irregular cells of random brightness
        p = rng.random((int(rng.integers(12, 90)), 2)); v = rng.uniform(0.1, 1.0, len(p))
        yy, xx = np.mgrid[0:128, 0:128] / 128
        i = np.argmin((xx[..., None] - p[:, 0]) ** 2 + (yy[..., None] - p[:, 1]) ** 2, -1)
        g = cv2.resize(v[i].astype(np.float32), (n, n), interpolation=cv2.INTER_NEAREST)
    elif kind == "blots":                                        # soft high-contrast blots of random scale
        q = _noise(rng, n, int(rng.integers(8, 70)))
        g = np.where(q > rng.uniform(0.4, 0.75), a, b) + 0.1 * (_noise(rng, n, 6) - 0.5)
    elif kind == "lines":                                        # scratches, cables, tape
        g = np.full((n, n), b, np.float32)
        for _ in range(int(rng.integers(5, 60))):
            c = rng.integers(0, n, 4)
            cv2.line(g, (int(c[0]), int(c[1])), (int(c[2]), int(c[3])), float(rng.uniform(0, 1)), int(rng.integers(1, 9)))
    elif kind == "wood":
        k = 8; row = (y * k).astype(int); off = rng.random(k)[row]
        g = 0.25 + 0.45 * rng.random(k)[row] + 0.12 * np.sin(60 * y + 8 * _noise(rng, n, 128) + 6 * off)
        g = np.where(((y * k) % 1 < 0.05) | (np.abs((x + off) % 1 - 0.5) < 0.006), 0.1, g)
    elif kind == "terrazzo":
        g = np.full((n, n), 0.7, np.float32)
        for _ in range(420):
            cv2.ellipse(g, (int(rng.integers(n)), int(rng.integers(n))),
                        (int(rng.integers(3, 16)), int(rng.integers(3, 10))), float(rng.uniform(0, 180)), 0, 360,
                        float(rng.uniform(0.1, 1.0)), -1)
    elif kind == "hex":
        g = np.full((n, n), 0.15, np.float32); r = n / 6
        for i in range(-1, 6):
            for j in range(-1, 8):
                c = (i * r * 1.5, (j + 0.5 * (i % 2)) * r * np.sqrt(3) * 0.77)
                pts = [(c[0] + 0.9 * r * np.cos(t), c[1] + 0.7 * r * np.sin(t)) for t in np.arange(6) * np.pi / 3]
                cv2.fillPoly(g, [np.array(pts, np.int32)], float(rng.uniform(0.35, 0.95)))
    else:
        raise ValueError(kind)
    return (255 * np.clip(g, 0, 1)).astype(np.uint8)


# ------------------------------------------------------------------ furniture and people
class _Adder:
    def __init__(self, spec, xy, yaw):
        self.w, self.xy, self.c, self.s = spec.worldbody, xy, np.cos(yaw), np.sin(yaw)
        self.q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def _p(self, p):
        return [self.xy[0] + self.c * p[0] - self.s * p[1], self.xy[1] + self.s * p[0] + self.c * p[1], p[2]]

    def box(self, p, half, g):
        self.w.add_geom(type=BOX, pos=self._p(p), size=list(half), quat=self.q, rgba=[*g, 1], contype=0, conaffinity=0)

    def cap(self, p0, p1, r, g, kind=CAP):
        self.w.add_geom(type=kind, fromto=[*self._p(p0), *self._p(p1)], size=[r, 0, 0], rgba=[*g, 1],
                        contype=0, conaffinity=0)

    def ball(self, p, r, g):
        self.w.add_geom(type=SPH, pos=self._p(p), size=[r, 0, 0], rgba=[*g, 1], contype=0, conaffinity=0)


def _col(rng, lo=0.05, hi=0.9):
    return np.clip(rng.uniform(lo, hi) + rng.uniform(-0.1, 0.1, 3), 0, 1)


def add_chair(spec, rng, xy):
    a = _Adder(spec, xy, rng.uniform(-np.pi, np.pi)); c, m = _col(rng), _col(rng, 0.05, 0.5)
    a.box((0, 0, 0.45), (0.21, 0.21, 0.02), c); a.box((-0.20, 0, 0.70), (0.015, 0.20, 0.17), c)
    for sx in (-0.18, 0.18):
        for sy in (-0.18, 0.18):
            a.cap((sx, sy, 0.02), (sx, sy, 0.43), 0.014, m)


def add_table(spec, rng, xy):
    a = _Adder(spec, xy, rng.uniform(-np.pi, np.pi)); L, W = rng.uniform(0.5, 0.8), rng.uniform(0.3, 0.42)
    c, m = _col(rng), _col(rng, 0.05, 0.5)
    a.box((0, 0, 0.73), (L, W, 0.018), c)
    for sx in (-L + 0.05, L - 0.05):
        for sy in (-W + 0.05, W - 0.05):
            a.cap((sx, sy, 0.02), (sx, sy, 0.71), 0.022, m)


def add_person(spec, rng, xy):
    a = _Adder(spec, xy, rng.uniform(-np.pi, np.pi)); s = rng.uniform(0.92, 1.08)
    legs, top, skin = _col(rng, 0.03, 0.5), _col(rng), rng.uniform(0.35, 0.85) * np.array([1.0, 0.8, 0.68])
    st = rng.uniform(0.0, 0.18)                                          # stride
    for sy, d in ((-0.10, st), (0.10, -st)):
        a.cap((d, sy, 0.10 * s), (0, sy * 0.9, 0.85 * s), 0.065, legs)
        a.box((d + 0.05, sy, 0.035), (0.13, 0.045, 0.035), _col(rng, 0.02, 0.4))
        a.cap((d * 0.8, sy * 2.3, 0.85 * s), (0, sy * 1.9, 1.38 * s), 0.042, top)
        a.ball((d * 0.8, sy * 2.3, 0.79 * s), 0.045, skin)
    a.cap((0, 0, 0.95 * s), (0, 0, 1.32 * s), 0.15, top)
    a.ball((0, 0, 1.63 * s), 0.105, skin)


def place(rng, n, centre, r0, r1, keep, gap=0.7):
    out = []
    for _ in range(400):
        if len(out) == n:
            break
        r, t = rng.uniform(r0, r1), rng.uniform(-np.pi, np.pi)
        p = np.asarray(centre) + r * np.array([np.cos(t), np.sin(t)])
        if all(np.linalg.norm(p - q) > gap for q in out) and all(np.linalg.norm(p - q) > 0.8 for q in keep):
            out.append(p)
    return out


def lab_decorator(rng, floor=None, light="normal", objects=None, centre=(0.0, 0.0), keep=(), arena=8.0):
    """objects: None | "around" (outside the arena, 4.3-6.5 m from its centre) |
    "near" (1.0-2.8 m from `centre`, the robot; `keep` = points to stay clear of, e.g. the drone)."""
    def deco(spec):
        if floor:
            f = os.path.join(tempfile.gettempdir(), f"floor_{os.getpid()}.png")
            cv2.imwrite(f, cv2.cvtColor(floor_texture(floor, rng), cv2.COLOR_GRAY2BGR))
            spec.add_texture(name="lab_floor", type=mujoco.mjtTexture.mjTEXTURE_2D, file=f)
            m = spec.add_material(name="lab_floor_mat", texrepeat=[1, 1], texuniform=True, reflectance=0.0)
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "lab_floor"
            for g in spec.worldbody.geoms:
                if g.name == "floor":
                    g.material = "lab_floor_mat"
                elif g.name.startswith("stair"):
                    g.material = "lab_floor_mat"
        if objects:
            n = {"around": (6, 3, 4), "near": (3, 1, 2)}[objects]
            r = {"around": (arena / 2 + 0.3, arena / 2 + 2.5), "near": (1.0, 2.8)}[objects]
            c = (0.0, 0.0) if objects == "around" else centre
            spots = place(rng, sum(n), c, *r, keep)
            kinds = [add_chair] * n[0] + [add_table] * n[1] + [add_person] * n[2]
            w, g = arena / 2 + 3.2, _col(rng, 0.3, 0.9)                      # plain walls behind them
            for x, y, sx, sy in ((w, 0, .02, w), (-w, 0, .02, w), (0, w, w, .02), (0, -w, w, .02)):
                spec.worldbody.add_geom(type=BOX, pos=[x, y, 1.4], size=[sx, sy, 1.4], rgba=[*g, 1],
                                        contype=0, conaffinity=0)
            for k in rng.permutation(len(spots)):
                kinds[k](spec, rng, spots[k])
    return deco


# ------------------------------------------------------------------ light (applied to the compiled model)
def set_light(m, light, rng):
    d0, a0 = m.light_diffuse.copy(), m.light_ambient.copy()
    h0 = m.vis.headlight.diffuse.copy(), m.vis.headlight.ambient.copy()
    k = {"normal": 1.0, "dim": 0.35, "dark": 0.15, "bright": 2.2, "side": 0.8}[light]
    m.light_diffuse[:], m.light_ambient[:] = d0 * k, a0 * k
    m.vis.headlight.diffuse[:], m.vis.headlight.ambient[:] = h0[0] * k, h0[1] * k
    if light == "side":                    # low sun / window: strong light from one side, hard shadows
        a = rng.uniform(-np.pi, np.pi)
        m.light_dir[:] = np.array([np.cos(a), np.sin(a), -0.45]) / np.linalg.norm([1, 0.45])
        m.light_diffuse[:] = 1.3
        m.vis.headlight.diffuse[:] = 0.05
        m.vis.headlight.ambient[:] = 0.15


def camera_light_noise(img, light, rng):
    """In the dark the sensor's noise does not shrink with the signal: add it to the picture."""
    s = {"normal": 0.0, "dim": 5.0, "dark": 9.0, "bright": 0.0, "side": 0.0}[light]
    if s == 0:
        return img
    return np.clip(img.astype(np.float32) + rng.normal(0, s, img.shape), 0, 255).astype(np.uint8)
