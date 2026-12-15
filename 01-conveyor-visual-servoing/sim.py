"""P1: eye-in-hand visual servoing of a gripper onto dough pieces on a moving conveyor.
MuJoCo is used for scene kinematics and RGB-D rendering; arm = task-space (mocap) tool with
velocity/acceleration limits and a first-order lag, mimicking a cobot under Cartesian control."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, cv2

W = H = 128
FOVY = 60.0
F = (H / 2) / np.tan(np.deg2rad(FOVY) / 2)
DT = 0.01  # robot control period (100 Hz)
VIS_DT = 1 / 15  # camera rate
HOVER = 0.30  # camera height above belt during approach [m]
N_PIECES = 3


def scene_xml():
    pieces = "".join(f"""
    <body name="d{i}" mocap="true" pos="{-1+i*0.3} 0 0.02">
      <geom name="g{i}" type="ellipsoid" size="0.06 0.035 0.02" material="dough" rgba="0.87 0.74 0.52 1" contype="0" conaffinity="0"/>
    </body>""" for i in range(N_PIECES))
    return f"""<mujoco><visual><headlight ambient=".4 .4 .4" diffuse=".5 .5 .5"/><global offwidth="640" offheight="480"/></visual>
  <asset><material name="dough" specular="0.05" shininess="0.1"/></asset>
  <worldbody>
    <light name="L" pos="0 0 2" dir="0 0 -1" diffuse=".6 .6 .6"/>
    <geom name="belt" type="plane" size="3 0.25 0.01" rgba="0.18 0.2 0.22 1"/>
    {pieces}
    <body name="tool" mocap="true" pos="0 0 {HOVER}">
      <camera name="wrist" pos="0 0 0" fovy="{FOVY}"/>
      <geom type="box" size="0.01 0.01 0.01" rgba="0 0 0 0" contype="0" conaffinity="0"/>
    </body>
  </worldbody></mujoco>"""


def yaw_quat(a):
    return np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])


class Scene:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_string(scene_xml())
        self.d = mujoco.MjData(self.m)
        self.rgb = mujoco.Renderer(self.m, H, W)
        self.dep = mujoco.Renderer(self.m, H, W)
        self.dep.enable_depth_rendering()

    def set_piece(self, i, p, yaw, size, rgba):
        bid = self.m.body(f"d{i}").mocapid[0]
        self.d.mocap_pos[bid] = p
        self.d.mocap_quat[bid] = yaw_quat(yaw)
        g = self.m.geom(f"g{i}")
        self.m.geom_size[g.id] = size
        self.m.geom_rgba[g.id] = rgba

    def set_cam_error(self, dxy, dyaw):
        c = self.m.camera("wrist").id
        self.m.cam_pos[c] = [dxy[0], dxy[1], 0]
        self.m.cam_quat[c] = yaw_quat(dyaw)

    def set_tool(self, p, yaw):
        bid = self.m.body("tool").mocapid[0]
        self.d.mocap_pos[bid] = p
        self.d.mocap_quat[bid] = yaw_quat(yaw)

    def render(self, rng, noise=4.0):
        mujoco.mj_forward(self.m, self.d)
        self.rgb.update_scene(self.d, "wrist")
        img = self.rgb.render().astype(np.float32)
        self.dep.update_scene(self.d, "wrist")
        depth = self.dep.render().copy()
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        depth = depth + rng.normal(0, 0.002, depth.shape)  # ~2 mm depth noise
        return img, depth


def perceive(img, depth, prev_uv=None):
    """Colour segmentation + image moments + depth. Returns features in image frame or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 0] >= 8) & (hsv[..., 0] <= 40) & (hsv[..., 1] > 25) & (hsv[..., 2] > 100)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    ref = np.array([W / 2, H / 2]) if prev_uv is None else prev_uv
    best = min(range(1, n), key=lambda k: np.linalg.norm(cents[k] - ref) if stats[k, 4] > 30 else 1e9)
    if stats[best, 4] <= 30:
        return None
    x, y, w, h, area = stats[best]
    if x == 0 or y == 0 or x + w >= W or y + h >= H:
        return None  # blob cut by image border -> unreliable
    blob = (lab == best).astype(np.uint8)
    mo = cv2.moments(blob, binaryImage=True)
    u, v = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
    th = 0.5 * np.arctan2(2 * mo["mu11"], mo["mu20"] - mo["mu02"])  # major axis, image frame
    dz = depth[blob > 0]
    z_top = np.percentile(dz, 5)  # nearest surface = top of dough
    belt = np.median(depth[(mask == 0)]) if (mask == 0).any() else np.nan
    return dict(u=u, v=v, th=th, z_top=z_top, z_mid=float(np.median(dz)), belt=belt, area=area)


CALIB = dict(f_scale=1.0)  # controller's belief about focal length relative to truth


def img_to_cam(u, v, Z):
    """pixel -> metric offset in camera frame (camera looks down, x right, y up)."""
    f = F * CALIB["f_scale"]
    return (u - W / 2) * Z / f, -(v - H / 2) * Z / f


def wrap_pi2(a):  # ellipse axis is symmetric mod pi
    return (a + np.pi / 2) % np.pi - np.pi / 2
