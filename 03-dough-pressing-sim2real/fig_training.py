"""PPO training curves from the saved logs (no simulation).  usage: python fig_training.py -> fig_training.png"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [
    ("no randomisation", "none_s0", "#9c9c9c"),
    ("randomised, guessed ranges", "full_s0", "#257de0"),
    ("fine-tuned on identified ranges, seed 0", "calib_s0", "#f47230"),
    ("fine-tuned on identified ranges, seed 1", "calib_s1", "#ee7fac"),
]


# ---------- pure computation ----------
def smooth(y, k=15):
    """Trailing moving average (each training batch is only 64 pieces, so raw success is noisy)."""
    y = np.asarray(y, float)
    c = np.cumsum(np.insert(y, 0, 0))
    out = np.empty_like(y)
    for i in range(len(y)):
        lo = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def curve(tag, offset):
    log = json.load(open(f"logs/ppo_log_{tag}.json"))
    it = np.array([r["it"] for r in log]) + offset
    return it, smooth([r["success"] * 100 for r in log])


# ---------- drawing ----------
def main():
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    n_full = len(json.load(open("logs/ppo_log_full_s0.json")))
    for label, tag, colour in RUNS:
        x, y = curve(tag, n_full if tag.startswith("calib") else 0)
        ax.plot(x, y, color=colour, lw=2, label=label)
    ax.axvline(n_full, color="#e6e6e6", lw=1.5, zorder=0)
    ax.text(n_full + 5, 3, "switch to identified ranges", fontsize=8, color="#666666")
    ax.set_xlabel("PPO iteration (64 dough pieces each)", fontsize=9, color="#666666")
    ax.set_ylabel("training pieces within ±0.4 mm, %", fontsize=9, color="#666666")
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=9)
    ax.grid(axis="y", color="#e6e6e6")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("PPO training on the fast MuJoCo model (moving average of 15 iterations)", fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig("fig_training.png")


if __name__ == "__main__":
    main()
