"""Animation: a wrist-camera gripper aligns with dough on a conveyor whose speed it does not know.

Top   : Kalman-filter velocity feed-forward, but each image is used as if it were taken 'now'.
Bottom: the same, plus timestamped latency compensation (fuse each image at its capture time, predict forward).
Both runs see the same dough pieces, belt speed and 100 ms camera latency.

usage: MUJOCO_GL=egl python animate.py   -> ../media/conveyor_servo.gif
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run import episode
from sim import Scene

RUNS = [
    ("Kalman feed-forward, no latency compensation", "ibvs_ff"),
    ("+ timestamped latency compensation", "ibvs_ff_lat"),
]
SEED = 3
LATENCY = 0.1
FRAME_EVERY = 5  # control steps (10 ms each) per frame
OUT = os.path.join(os.path.dirname(__file__), "..", "media", "conveyor_servo.gif")


# ---------- pure computation ----------
def overview_camera():
    cam = mujoco.MjvCamera()
    cam.distance = 0.42
    cam.elevation = -55
    cam.azimuth = 90
    return cam


def tool_marker_pose(tool, yaw):
    """Pose of a translucent jaw-shaped box drawn at the tool position (the sim tool itself is invisible)."""
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).ravel()
    return np.asarray(tool, float), rot


# ---------- side effects: simulate and render ----------
def record(mode):
    """Run one episode with the given controller and return rendered frames + result."""
    scene = Scene()
    big = mujoco.Renderer(scene.m, 300, 420)
    wrist = mujoco.Renderer(scene.m, 128, 128)
    cam = overview_camera()
    frames = []
    step = {"k": 0}

    def on_step(t, sc, tool, yaw):
        step["k"] += 1
        if step["k"] % FRAME_EVERY:
            return
        sc.set_tool(tool, yaw)  # move the (invisible) camera body so the wrist view is current
        mujoco.mj_forward(sc.m, sc.d)
        cam.lookat[:] = [tool[0], 0.0, 0.04]
        big.update_scene(sc.d, cam)
        pos, rot = tool_marker_pose(tool, yaw)
        g = big.scene.geoms[big.scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_BOX,
            np.array([0.07, 0.012, 0.01]),
            pos,
            rot,
            np.array([0.2, 0.45, 0.85, 0.8], np.float32),
        )
        big.scene.ngeom += 1
        wrist.update_scene(sc.d, "wrist")
        view = wrist.render().copy()
        if tool[2] < 0.12 and frames:  # too close to the dough to see it: keep the last informative view
            view = frames[-1]["wrist"]
        frames.append(dict(t=t, overview=big.render().copy(), wrist=view, z=tool[2]))

    rng = np.random.default_rng(SEED)
    result = episode(mode, rng, latency=LATENCY, scene=scene, on_step=on_step)
    return frames, result


def compose(runs, k):
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 6.0), dpi=66, gridspec_kw=dict(width_ratios=[3.2, 1.6]))
    for row, (title, frames, res) in enumerate(runs):
        f = frames[min(k, len(frames) - 1)]
        done = k >= len(frames) - 1
        axs[row, 0].imshow(f["overview"])
        axs[row, 0].axis("off")
        axs[row, 0].set_title(title, fontsize=10.5, loc="left")
        axs[row, 1].imshow(f["wrist"])
        axs[row, 1].axis("off")
        axs[row, 1].set_title("wrist camera" + (" (last view)" if f["z"] < 0.12 else ""), fontsize=9)
        if done:
            ok = res["success"]
            msg = f"grasp error {res['exy'] * 1000:.1f} mm, {res['eyaw']:.1f}°"
            axs[row, 0].text(
                0.02,
                0.05,
                msg,
                transform=axs[row, 0].transAxes,
                fontsize=10.5,
                color="white",
                bbox=dict(facecolor="#1a7f37" if ok else "#c62828", edgecolor="none", pad=4),
            )
    fig.suptitle(
        f"Dough on a conveyor, belt speed unknown ±25 %, camera latency {LATENCY * 1000:.0f} ms",
        fontsize=11.5,
        x=0.02,
        ha="left",
    )
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def main():
    runs = []
    for title, mode in RUNS:
        frames, res = record(mode)
        print(mode, {k: res.get(k) for k in ("success", "exy", "eyaw", "t")})
        runs.append((title, frames, res))
    n = max(len(fr) for _, fr, _ in runs)
    images = [compose(runs, k) for k in range(n)]
    images += [images[-1]] * 15
    imageio.mimsave(OUT, images, duration=0.1, loop=0)
    print("wrote", OUT, len(images), "frames")


if __name__ == "__main__":
    main()
