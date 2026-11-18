"""Scene: GO2 with a landing pad + ArUco on its back, and a Crazyflie with a
downward AI-deck camera. Everything is moved kinematically (we set qpos and
call mj_forward), the motion itself comes from go2_random.py / drone_model.py.
"""
import os
import cv2
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))

# --- Geometry (metres) ---
PAD_SIZE = 0.16          # landing pad side
MARKER_SIZE = 0.12       # ArUco side (black square, without the white border)
PAD_TOP_Z = 0.075        # pad top surface above the GO2 base origin
MARKER_ID = 0
ARUCO_DICT = cv2.aruco.DICT_4X4_50

# --- AI deck camera (approximate, calibrate on the real one!) ---
CAM_W, CAM_H = 324, 244
CAM_FOVY = 71.0          # vertical field of view, degrees
CAM_OFFSET_Z = -0.02     # camera below the drone centre


def make_pad_texture(path, px_per_m=2000):
    """White square pad with the ArUco marker in the middle."""
    pad_px = int(PAD_SIZE * px_per_m)
    mk_px = int(MARKER_SIZE * px_per_m)
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    marker = cv2.aruco.generateImageMarker(d, MARKER_ID, mk_px)
    img = np.full((pad_px, pad_px), 255, np.uint8)
    o = (pad_px - mk_px) // 2
    img[o:o + mk_px, o:o + mk_px] = marker
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    return path


def build_model(menagerie_dir, arena=5.0):
    go2 = mujoco.MjSpec.from_file(os.path.join(menagerie_dir, "unitree_go2", "scene.xml"))
    cf = mujoco.MjSpec.from_file(os.path.join(menagerie_dir, "bitcraze_crazyflie_2", "cf2.xml"))

    cf.option.density = 0
    cf.option.viscosity = 0
    cf.option.integrator = go2.option.integrator
    # Kinematic playback: no contacts needed, keep rendering only.
    go2.option.gravity = [0, 0, 0]

    # Landing pad with the marker texture on the GO2 base.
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

    # Arena border lines on the floor (visual only).
    h = arena / 2
    for i, (x, y, sx, sy) in enumerate([(0, h, h, .01), (0, -h, h, .01), (h, 0, .01, h), (-h, 0, .01, h)]):
        go2.worldbody.add_geom(name=f"wall{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, 0.002],
                               pos=[x, y, 0.002], rgba=[0.9, 0.3, 0.1, 1], contype=0, conaffinity=0)

    # Downward AI-deck camera on the Crazyflie (MuJoCo cameras look along -z).
    cfb = cf.body("cf2")
    cfb.add_camera(name="aideck", pos=[0, 0, CAM_OFFSET_Z], fovy=CAM_FOVY)
    frame = go2.worldbody.add_frame()
    frame.attach_body(cfb, "cf_", "")

    # A chase camera for the video.
    go2.worldbody.add_camera(name="overview", pos=[0, -5.2, 4.2], xyaxes=[1, 0, 0, 0, 0.63, 0.78], fovy=55)

    go2.visual.global_.offwidth = 1280
    go2.visual.global_.offheight = 720
    model = go2.compile()
    return model


class SceneIO:
    """Helpers to write poses into qpos and read camera / pad poses."""

    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)
        self.go2_jnt = model.joint(model.body("base").jntadr[0])
        self.cf_jnt = model.joint(model.body("cf_cf2").jntadr[0])
        self.go2_q = self.go2_jnt.qposadr[0]
        self.cf_q = self.cf_jnt.qposadr[0]
        key = model.key("home")
        self.d.qpos[:] = 0
        self.d.qpos[self.go2_q:self.go2_q + 19] = key.qpos[:19]
        self.home_legs = key.qpos[7:19].copy()
        self.cam_id = model.camera("cf_aideck").id
        self.pad_site = model.site("pad_center").id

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


def camera_matrix():
    fy = (CAM_H / 2) / np.tan(np.deg2rad(CAM_FOVY) / 2)
    return np.array([[fy, 0, CAM_W / 2], [0, fy, CAM_H / 2], [0, 0, 1]], dtype=np.float64)
