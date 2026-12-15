"""Animation: two PPO policies press the same dough piece on the high-fidelity 'real plant'.

Left : policy trained with domain randomisation over guessed material ranges.
Right: policy retrained on the ranges found by system identification (16 probe presses).

usage: MUJOCO_GL=egl python animate.py   -> ../media/press_sim2real.gif
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env import NOMINAL, PressEnv
from ppo import AC

POLICIES = [("Randomised over guessed ranges", "full_s0"), ("Randomised over identified ranges", "calib_s0")]
TARGET_RATIO = 0.84
OUT = os.path.join(os.path.dirname(__file__), "..", "media", "press_sim2real.gif")


# ---------- pure computation ----------
def plant_params():
    """One typical 'real' dough piece (from the test distribution) with one control period of latency."""
    p = dict(NOMINAL)
    p.update(young=5.8e4, yld=0.03, lat=1)
    return p


def make_camera():
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.03]
    cam.distance = 0.2
    cam.elevation = -8
    cam.azimuth = 125
    return cam


def load_policy(tag):
    ac = AC()
    ac.load_state_dict(torch.load(f"policies/ppo_{tag}.pt"))
    return ac


# ---------- side effects: simulate, render ----------
def rollout_frames(tag, renderer, cam, hold=12):
    """Run one episode and return (frames, compression trace, force trace, final error mm, target mm)."""
    ac = load_policy(tag)
    env = PressEnv("full", "none", seed=0)
    obs = env.reset(params=plant_params(), target_ratio=TARGET_RATIO)
    frames, comp, force = [], [], []
    done, info = False, {}
    while not done:
        action = ac.act(obs)
        obs, _, done, info = env.step(action)  # advances the MuJoCo plant
        if not done:
            comp.append(obs[1] / 5 * 100)
            force.append(obs[3] * 20)
            renderer.update_scene(env.plant.d, cam)
            frames.append(renderer.render().copy())
    renderer.update_scene(env.plant.d, cam)  # after release and springback
    final = renderer.render().copy()
    frames += [final] * hold
    target_mm = env.htgt * 1e3
    return frames, comp, force, info["err"], target_mm


def compose(panels, k, n_hold):
    """Draw frame k of every panel into one figure and return it as an RGB array."""
    fig, axs = plt.subplots(2, len(panels), figsize=(9.6, 6.0), dpi=80, gridspec_kw=dict(height_ratios=[3, 1.4]))
    for col, (title, (frames, comp, force, err, tgt)) in enumerate(panels):
        i = min(k, len(frames) - 1)
        n_press = len(frames) - n_hold
        ax = axs[0, col]
        ax.imshow(frames[i][130:])  # crop the empty sky above the scene
        ax.axis("off")
        ax.set_title(title, fontsize=11)
        released = i >= n_press
        if released:
            ok = abs(err) < 0.4
            colour = "#1a7f37" if ok else "#c62828"
            ax.text(
                0.5,
                0.04,
                f"after springback: {err:+.2f} mm from target",
                transform=ax.transAxes,
                ha="center",
                fontsize=11,
                color="white",
                bbox=dict(facecolor=colour, edgecolor="none", pad=4),
            )
        tr = axs[1, col]
        j = min(i + 1, len(comp))
        tr.plot(comp[:j], force[:j], color="#257de0", lw=2)
        tr.set_xlim(0, max(max(c) for _, (_, c, _, _, _) in panels) * 1.1)
        tr.set_ylim(
            min(min(f) for _, (_, _, f, _, _) in panels) - 1, max(max(f) for _, (_, _, f, _, _) in panels) * 1.1
        )
        tr.set_xlabel("tool compression (%)", fontsize=9)
        tr.set_ylabel("wrist force (N)", fontsize=9)
        tr.tick_params(labelsize=8)
        tr.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Same PPO architecture, same 'real' dough: target thickness ±0.4 mm", fontsize=12)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def main():
    plant = PressEnv("full", "none", seed=0).plant
    renderer = mujoco.Renderer(plant.m, 360, 480)
    cam = make_camera()
    hold = 18
    panels = []
    for title, tag in POLICIES:
        # each rollout builds its own env; the renderer only needs a model with the same geometry
        frames, comp, force, err, tgt = rollout_frames(tag, renderer, cam, hold)
        panels.append((title, (frames, comp, force, err, tgt)))
        print(tag, "error mm", round(err, 3))
    n = max(len(p[1][0]) for p in panels)
    images = [compose(panels, k, hold) for k in range(n)]
    imageio.mimsave(OUT, images, duration=0.14, loop=0)
    print("wrote", OUT, len(images), "frames")


if __name__ == "__main__":
    main()
