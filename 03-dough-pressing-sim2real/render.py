import os

os.environ["MUJOCO_GL"] = "egl"
import numpy as np, mujoco, torch, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from env import PressEnv, NOMINAL
from ppo import AC

ac = AC()
ac.load_state_dict(torch.load("policies/ppo_calib_s0.pt"))
env = PressEnv("full", "none", seed=0)
p = dict(NOMINAL)
p.update(young=6e4, yld=0.03, lat=1)
o = env.reset(params=p, target_ratio=0.82)
m, d = env.plant.m, env.plant.d
r = mujoco.Renderer(m, 360, 480)
cam = mujoco.MjvCamera()
cam.lookat[:] = [0, 0, 0.03]
cam.distance = 0.28
cam.elevation = -18
cam.azimuth = 120
frames = []
Fs = []
cs = []


def snap(lbl):
    r.update_scene(d, cam)
    frames.append((r.render().copy(), lbl))


snap("start")
done = False
k = 0
best = None
while not done:
    a = ac.act(o)
    o, rew, done, info = env.step(a) if True else None
    k += 1
    if not done:
        cs.append(o[1] / 5 * 100)
        Fs.append(o[3] * 20)
        if best is None or o[1] > best[0]:
            best = (o[1], None)
            r.update_scene(d, cam)
            pressed = r.render().copy()
frames.append((pressed, "deepest press"))
snap(f"after release, error {info['err']:+.2f} mm")
fig, axs = plt.subplots(1, 4, figsize=(13, 2.9), dpi=130)
for a, (im, lbl) in zip(axs[:3], frames):
    a.imshow(im)
    a.set_title(lbl, fontsize=9)
    a.axis("off")
axs[3].plot(cs, Fs, color="#257de0", lw=2)
axs[3].set_xlabel("tool compression (%)", fontsize=8)
axs[3].set_ylabel("wrist force (N, noisy)", fontsize=8)
axs[3].set_title("force-depth trace the policy sees", fontsize=9)
axs[3].tick_params(labelsize=7)
axs[3].spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("fig_press_frames.png")
print(info)
