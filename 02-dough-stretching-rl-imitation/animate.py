"""Animation: two arms stretch the same dough piece to 2.5x its length.

Left : fixed-speed program (6 cm/s), the kind of hard-coded motion a cell would run.
Right: stress-regulated loop (target 0.7 x prior strength), same rod, same thin spots.
Segment colour = true stress / tear strength, so you can watch the neck form.

usage: python animate.py   -> ../media/stretch_necking.gif
"""

import os

import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from ctrl import A0, T_MAX, TARGET
from rod import DT, L0, N_SEG, TwoArm, sample_batch

SB_PRIOR = 2.1e4  # median strength of the nominal batch (known prior)
FRAME_EVERY = 0.1  # s of simulated time per frame
OUT = os.path.join(os.path.dirname(__file__), "..", "media", "stretch_necking.gif")


# ---------- pure computation ----------
def fixed_speed(v):
    return lambda L, F: v


def stress_loop(frac, k=1e-5):
    """Stretch speed from the stress error; stress estimated with a uniform cross-section."""

    def policy(L, F):
        sigma = F * L / (A0 * L0)
        return float(np.clip(k * (frac * SB_PRIOR - sigma), 0, 0.15))

    return policy


# ---------- side effects: simulate ----------
def simulate(policy, params, seed):
    """Run one piece; return a list of snapshots (t, x_left, x_right, lp, V, F, sb, torn, reached)."""
    rng = np.random.default_rng(seed)
    cell = TwoArm(params, rng)
    snaps, next_snap, finished_at = [], 0.0, None
    while cell.t < T_MAX:
        L = cell.x[:, 1] - cell.x[:, 0]
        reached = bool(L[0] >= TARGET)
        torn = bool(cell.rod.torn[0])
        if cell.t >= next_snap - 1e-9:
            snaps.append(
                dict(
                    t=cell.t,
                    xl=cell.x[0, 0],
                    xr=cell.x[0, 1],
                    lp=cell.rod.lp[0].copy(),
                    V=cell.rod.V[0].copy(),
                    F=float(cell.rod.F[0]),
                    sb=float(params["sb"][0]),
                    torn=torn,
                    reached=reached,
                )
            )
            next_snap += FRAME_EVERY
        if reached or torn:
            finished_at = finished_at if finished_at is not None else cell.t
            if cell.t - finished_at > 1.0:
                break
            v = 0.0
        else:
            v = policy(L[0], float(cell.rod.F[0]))
        cell.step(np.array([[v / 2, v / 2]]))  # advances arms and dough
    return snaps


# ---------- drawing ----------
CMAP = plt.get_cmap("YlOrRd")


def draw_panel(ax, title, s, x_span):
    ax.set_xlim(-x_span, x_span)
    ax.set_ylim(-0.045, 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11, loc="left")
    V = s["V"]
    span = s["xr"] - s["xl"]
    stress_ratio = s["F"] / (V / s["lp"]) / s["sb"]
    if s["torn"]:  # the two halves relax back to their plastic length and stay on their gripper
        neck = int(np.argmin(np.sqrt(V / s["lp"])))
        lengths = s["lp"]
        starts = np.concatenate(
            [
                s["xl"] + np.concatenate([[0], np.cumsum(lengths[:neck])])[: neck + 1],
                s["xr"] - np.cumsum(lengths[neck + 1 :][::-1])[::-1],
            ]
        )
    else:  # elastic + plastic stretch shared in proportion to plastic length
        lengths = s["lp"] * span / s["lp"].sum()
        starts = s["xl"] + np.concatenate([[0], np.cumsum(lengths)[:-1]])
    radius = np.sqrt(V / (np.pi * lengths))
    for x0, l, r, q in zip(starts, lengths, radius, stress_ratio):
        colour = "#e8d3a6" if s["torn"] else CMAP(np.clip(q, 0, 1) * 0.9 + 0.05)
        ax.add_patch(Rectangle((x0, -r), l, 2 * r, facecolor=colour, edgecolor="none"))
    for xa in (s["xl"], s["xr"]):
        ax.add_patch(Rectangle((xa - 0.012 if xa == s["xl"] else xa, -0.03), 0.012, 0.06, facecolor="#5f6b7a"))
    status = "TORN" if s["torn"] else ("2.5x reached" if s["reached"] else "stretching")
    colour = "#c62828" if s["torn"] else ("#1a7f37" if s["reached"] else "#444444")
    ax.text(-x_span, -0.043, f"t = {s['t']:.1f} s   length = {span / L0:.2f} x   {status}", fontsize=10, color=colour)


def compose(panels, k, x_span):
    fig, axs = plt.subplots(len(panels), 1, figsize=(9.0, 4.6), dpi=80)
    for ax, (title, snaps) in zip(axs, panels):
        draw_panel(ax, title, snaps[min(k, len(snaps) - 1)], x_span)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axs, fraction=0.025, pad=0.01)
    cb.set_label("stress / tear strength", fontsize=9)
    fig.suptitle("Viscoplastic dough: thin spots neck and tear", fontsize=12, x=0.02, ha="left")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def pick_piece(seed_range=range(200)):
    """First piece where the fixed program tears and the stress loop does not (most pieces behave like this
    only at the fast fixed speed: 9.6 % tear at 6 cm/s, 0.2 % for the loop)."""
    for seed in seed_range:
        params = sample_batch(np.random.default_rng(seed), 1)
        a = simulate(fixed_speed(0.06), params, seed)
        b = simulate(stress_loop(0.7), params, seed)
        if a[-1]["torn"] and b[-1]["reached"]:
            return params, seed, a, b
    raise RuntimeError("no example piece found")


def main():
    params, seed, snaps_fixed, snaps_loop = pick_piece()
    print("example piece seed", seed)
    panels = [("Fixed program, 6 cm/s", snaps_fixed), ("Stress-regulated loop", snaps_loop)]
    x_span = 2.7 * L0 / 2
    n = max(len(s) for _, s in panels)
    images = [compose(panels, k, x_span) for k in range(n)]
    images += [images[-1]] * 10
    imageio.mimsave(OUT, images, duration=0.1, loop=0)
    print("wrote", OUT, len(images), "frames")


if __name__ == "__main__":
    main()
