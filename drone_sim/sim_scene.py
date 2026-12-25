"""Scene for drone_sim v3: stepped pyramid (steps of 12 cm on all 4 sides), GO2 with a landing pad
and ArUco on its back, and a Crazyflie with
  - Flow deck underneath (ToF + optical flow, simulated with ray casting),
  - AI deck on top, its camera on a small mount at the front edge looking down.
Everything is moved kinematically (qpos + mj_forward).
"""
import os
import cv2
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))

# --- Landing pad (metres) ---
# Nested ArUco: a big marker for distance and a small one in its centre for
# the last centimetres. The big id (10) has its 4 central cells black, so the
# small marker (with a thin white margin) sits inside them without changing
# any bit of the big one.
PAD_SIZE = 0.28
MARKER_SIZE = 0.25           # big marker (id 10)
SMALL_SIZE = 0.060           # small marker (id 1) in the centre
SMALL_MARGIN = 0.005         # white quiet zone around the small marker
PAD_TOP_Z = 0.092            # pad top above the GO2 base origin
MARKER_ID = 10
SMALL_ID = 1
MARKERS = {MARKER_ID: MARKER_SIZE, SMALL_ID: SMALL_SIZE}
ARUCO_DICT = cv2.aruco.DICT_4X4_50

# --- AI deck camera (approximate: calibrate the real one) ---
CAM_W, CAM_H = 324, 244
CAM_FOVY = 71.0
CAM_OFFSET = np.array([0.035, 0.0, -0.01])   # front edge
CAM_TILT_DEG = 25.0          # camera pitched forward from straight down

# --- Stairs: a stepped pyramid, steps on all 4 sides ---
# 3 steps of 10 cm (30 cm deep) up to a 0.9 x 0.9 m top at 30 cm.
# Each entry: (centre x, centre y, half x, half y, top z).
STEP_H, STEP_D, TOP_HALF = 0.10, 0.30, 0.45
STAIRS = [(0.0, 0.0, TOP_HALF + STEP_D * (2 - k), TOP_HALF + STEP_D * (2 - k), STEP_H * (k + 1))
          for k in range(3)]


def load_terrain(path, env):
    """Terrain from a .npy of nature_terrain.py (or levelXX.npy): rows
    (centre x, centre y, half x, half y, top z) for build_model(boxes=...)."""
    a = np.load(path)
    env = int(env) % len(a)
    r = a[env]
    r = r[r[:, 2] < 50]                       # used boxes
    return np.stack([r[:, 0], r[:, 1], r[:, 7], r[:, 8], r[:, 2] + r[:, 9]], 1)


def ground_height(x, y):
    """Floor / stair height under (x, y)."""
    h = 0.0
    for cx, cy, sx, sy, top in STAIRS:
        if abs(x - cx) <= sx and abs(y - cy) <= sy:
            h = max(h, top)
    return h


def make_pad_texture(path, px_per_m=4000):
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    pad_px = int(PAD_SIZE * px_per_m)
    mk_px = int(MARKER_SIZE * px_per_m) // 6 * 6
    img = np.full((pad_px, pad_px), 255, np.uint8)
    o = (pad_px - mk_px) // 2
    img[o:o + mk_px, o:o + mk_px] = cv2.aruco.generateImageMarker(d, MARKER_ID, mk_px)
    sm_px = int(SMALL_SIZE * px_per_m) // 6 * 6
    q_px = sm_px + 2 * int(SMALL_MARGIN * px_per_m)
    c = pad_px // 2
    img[c - q_px // 2:c - q_px // 2 + q_px, c - q_px // 2:c - q_px // 2 + q_px] = 255
    img[c - sm_px // 2:c - sm_px // 2 + sm_px, c - sm_px // 2:c - sm_px // 2 + sm_px] = \
        cv2.aruco.generateImageMarker(d, SMALL_ID, sm_px)
    tmp = f"{path}.{os.getpid()}.png"
    cv2.imwrite(tmp, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    os.replace(tmp, path)   # atomic: parallel workers never read a half-written file
    return path


def build_model(menagerie_dir, arena=8.0, stairs=True, cam_tilt_deg=None, boxes=None, decorate=None):
    """boxes: terrain from a GO2 recording (record_go2.py) instead of the
    single pyramid, rows (centre x, centre y, half x, half y, top z).
    decorate: optional function(spec) that adds lab floor / lights / furniture (lab_scene.py)."""
    global CAM_TILT_DEG
    if boxes is not None:
        STAIRS[:] = [tuple(map(float, b)) for b in boxes]
    if cam_tilt_deg is not None:
        CAM_TILT_DEG = cam_tilt_deg
    go2 = mujoco.MjSpec.from_file(os.path.join(menagerie_dir, "unitree_go2", "scene.xml"))
    cf = mujoco.MjSpec.from_file(os.path.join(menagerie_dir, "bitcraze_crazyflie_2", "cf2.xml"))
    cf.option.density = 0
    cf.option.viscosity = 0
    cf.option.integrator = go2.option.integrator
    go2.option.gravity = [0, 0, 0]

    tex_path = make_pad_texture(os.path.join(HERE, "pad_texture.png"))
    go2.add_texture(name="pad_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=tex_path)
    mat = go2.add_material(name="pad_mat")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "pad_tex"
    base = go2.body("base")
    base.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[PAD_SIZE / 2, PAD_SIZE / 2, 0.003],
                  pos=[0, 0, PAD_TOP_Z - 0.003], material="pad_mat",
                  contype=0, conaffinity=0)
    base.add_site(name="pad_center", pos=[0, 0, PAD_TOP_Z])

    if stairs:
        for i, (cx, cy, sx, sy, top) in enumerate(STAIRS):
            g = 0.55 + 0.08 * (i % 2)
            go2.worldbody.add_geom(name=f"stair{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                   size=[sx, sy, top / 2], pos=[cx, cy, top / 2],
                                   rgba=[g, g, g + 0.05, 1], contype=0, conaffinity=0)

    h = arena / 2
    for i, (x, y, sx, sy) in enumerate([(0, h, h, .01), (0, -h, h, .01), (h, 0, .01, h), (-h, 0, .01, h)]):
        go2.worldbody.add_geom(name=f"wall{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, 0.002],
                               pos=[x, y, 0.002], rgba=[0.9, 0.3, 0.1, 1], contype=0, conaffinity=0)

    cfb = cf.body("cf2")
    cfb.add_camera(name="aideck", pos=CAM_OFFSET.tolist(), fovy=CAM_FOVY,
                   euler=[0.0, -CAM_TILT_DEG, 0.0])   # degrees (compiler default)
    frame = go2.worldbody.add_frame()
    frame.attach_body(cfb, "cf_", "")

    if decorate is not None:
        decorate(go2)
    go2.visual.global_.offwidth = 1280
    go2.visual.global_.offheight = 720
    return go2.compile()


class SceneIO:
    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)
        self.go2_q = model.joint(model.body("base").jntadr[0]).qposadr[0]
        self.cf_q = model.joint(model.body("cf_cf2").jntadr[0]).qposadr[0]
        key = model.key("home")
        self.d.qpos[:] = 0
        self.d.qpos[self.go2_q:self.go2_q + 19] = key.qpos[:19]
        self.cam_id = model.camera("cf_aideck").id
        self.pad_site = model.site("pad_center").id
        self.cf_body = model.body("cf_cf2").id
        # Every body of the GO2 (to tell "the ray hit the robot" from "the floor").
        root = model.body("base").id
        self.go2_bodies = {b for b in range(model.nbody) if self._is_under(b, root)}

    def _is_under(self, b, root):
        while b != 0:
            if b == root:
                return True
            b = self.m.body_parentid[b]
        return False

    def set_go2(self, pos, quat, legs):
        q = self.go2_q
        self.d.qpos[q:q + 3] = pos
        self.d.qpos[q + 3:q + 7] = quat
        self.d.qpos[q + 7:q + 19] = legs

    def set_drone(self, pos, quat):
        q = self.cf_q
        self.d.qpos[q:q + 3] = pos
        self.d.qpos[q + 3:q + 7] = quat

    def forward(self):
        mujoco.mj_forward(self.m, self.d)

    def pad_pose(self):
        return self.d.site_xpos[self.pad_site].copy(), self.d.site_xmat[self.pad_site].reshape(3, 3).copy()

    def cam_pose(self):
        return self.d.cam_xpos[self.cam_id].copy(), self.d.cam_xmat[self.cam_id].reshape(3, 3).copy()

    def ray_down(self, origin, direction):
        """Distance along `direction` to the first surface (drone excluded),
        and whether that surface belongs to the GO2."""
        gid = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(self.m, self.d, np.asarray(origin, float), np.asarray(direction, float),
                             None, 1, self.cf_body, gid)
        if dist < 0:
            return None, False
        on_robot = self.m.geom_bodyid[gid[0]] in self.go2_bodies
        return float(dist), bool(on_robot)


def camera_matrix():
    fy = (CAM_H / 2) / np.tan(np.deg2rad(CAM_FOVY) / 2)
    return np.array([[fy, 0, CAM_W / 2], [0, fy, CAM_H / 2], [0, 0, 1]], dtype=np.float64)
