import json, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def S(s, c):
    return json.load(open(f"evals/eval_{s}_{c}.json"))["summary"]


rows = [
    ("PPO, no randomisation", "none_s0"),
    ("PPO, randomised (guessed ranges)", "full_s0"),
    ("PPO, randomised (ranges from system ID)*", "calib_s0"),
    ("Fixed program (retuned on the plant)", "offset0.042"),
    ("Two-stroke (measure springback, re-press)", "twostroke"),
    ("Naive (press to target)", "naive"),
]
fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=150)
y = np.arange(len(rows))[::-1]
h = 0.36
for k, (lab, col, suf) in enumerate([("single piece", "#257de0", ""), ("+ run-to-run correction", "#f47230", "+r2r")]):
    v = [S("real", c + suf)["success"] * 100 for _, c in rows]
    yy = y + (h / 2 + 0.02) * (1 if k == 0 else -1)
    ax.barh(yy, v, height=h, color=col, label=lab)
    for a, b in zip(yy, v):
        ax.text(b + 1, a, f"{b:.0f}%", va="center", fontsize=8, color="#333")
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
ax.set_xlabel("pieces within ±0.4 mm of target thickness (%), simulated 'real plant', 100 pieces", fontsize=8.5)
ax.set_xlim(0, 75)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e6e6e6")
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
ax.set_title("Cross-fidelity transfer: PPO dough-pressing policy on the finer FEM plant", fontsize=10, loc="left")
fig.text(
    0.01,
    0.01,
    "* seed 0 shown; second seed: 20 % single piece, 53 % with run-to-run correction",
    fontsize=7,
    color="#666",
)
plt.tight_layout()
plt.savefig("fig_sim2real.png")
# calibration scatter
c = json.load(open("calib.json"))["ident"]
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.2), dpi=150)
for a, (k1, k2, nm) in zip(axs, [("true_E", "id_E", "Young's modulus E (kPa)"), ("true_y", "id_y", "yield strain")]):
    sc = 1e-3 if k1 == "true_E" else 1.0
    t = np.array([d[k1] for d in c]) * sc
    i = np.array([d[k2] for d in c]) * sc
    a.scatter(t, i, s=30, color="#257de0", edgecolor="white", linewidth=1)
    lo, hi = min(t.min(), i.min()) * 0.8, max(t.max(), i.max()) * 1.2
    a.plot([lo, hi], [lo, hi], color="#9c9c9c", lw=1, ls="--")
    a.text(hi, hi, " sim = real", fontsize=7, color="#666", va="top", ha="right")
    a.set_xlabel(f"real plant {nm}", fontsize=8)
    a.set_ylabel(f"identified training-sim {nm}", fontsize=8)
    a.tick_params(labelsize=7)
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    "Real-to-sim system ID from 16 probe presses: sim needs ~0.5x E and ~1.4x yield", fontsize=9, x=0.02, ha="left"
)
plt.tight_layout()
plt.savefig("fig_calib.png")
