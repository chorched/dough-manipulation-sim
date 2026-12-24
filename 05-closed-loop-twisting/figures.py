"""Figures and the result table from results/*.json. Usage: python figures.py"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import strands as S

HERE = Path(__file__).parent
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    d = json.loads((HERE / "results" / f"{name}.json").read_text())
    d["turns"] = np.array([r["metrics"]["turns"] for r in d["rows"]], float)
    d["ok"] = np.array([r["success"] for r in d["rows"]], bool)
    d["share"] = np.array([r["metrics"]["true"] / r["metrics"]["cmd"] for r in d["rows"]])    # of the gripper turn
    return d


def wilson(k, n, z=1.96):
    """95 % interval of a success rate."""
    p, c = k / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (p + z * z / (2 * n) - half) / c, (p + z * z / (2 * n) + half) / c


def mcnemar(a, b):
    """Pieces only a gets right, pieces only b gets right, two-sided exact p for the same pieces."""
    x, y = int((a & ~b).sum()), int((~a & b).sum())
    n = x + y
    return x, y, min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)


def table(names, reference):
    ref = load(reference)["ok"]
    for name in names:
        d = load(name)
        lo, hi = wilson(d["ok"].sum(), len(d["ok"]))
        x, y, p = mcnemar(ref, d["ok"])
        print(f"{name:28s} {d['ok'].sum():2d}/{len(d['ok'])}  95 % {lo:.0%}-{hi:.0%}  turns {d['turns'].mean():.2f} +- {d['turns'].std():.2f}"
              f"  against {reference}: {x} only there, {y} only here, p = {p:.2g}")


def slip_figure(left, right, out):
    """Final turns against the share of the gripper turn that reached the dough, same pieces, two controllers."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), dpi=170, sharex=True, sharey=True)
    for ax, (name, title) in zip(axes, (left, right)):
        d = load(name)
        good = np.abs(d["turns"] - S.TARGET) <= S.TOLERANCE
        ax.axhspan(S.TARGET - S.TOLERANCE, S.TARGET + S.TOLERANCE, color="#eef3f8", lw=0)
        ax.scatter(100 * d["share"][good], d["turns"][good], s=34, color=BLUE, edgecolor="white", lw=0.8, label="turns in tolerance", zorder=3)
        ax.scatter(100 * d["share"][~good], d["turns"][~good], s=36, color=ORANGE, marker="X", edgecolor="white", lw=0.6, label="too few or too many turns", zorder=3)
        ax.set_title(f"{title}\n{good.sum()} of {len(good)} in tolerance", loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("share of the gripper turn that reaches the dough (%)")
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.text(0.98, 0.04, f"r = {np.corrcoef(d['share'], d['turns'])[0, 1]:.2f}", transform=ax.transAxes, ha="right", color=MUTED)
    axes[0].set_ylabel("turns left after release")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.5, labelcolor=INK, handletextpad=0.2)
    fig.text(0.01, 0.005, "Simulation. The same 64 random pieces in both panels; shaded: accepted turns.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def verification_figures(fit_out, grid_out):
    """Error of the dough model as terms are added; contact force on three grids."""
    d = json.loads((HERE / "results" / "verification.json").read_text())
    fit, force = d["material_fit_mean_relative_error_percent"], d["compression_force_at_50_percent_strain_N"]
    fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=170)
    x = np.arange(len(fit["models"]))
    for shift, key, color, label in ((-0.19, "fitted_curves", BLUE, "curves used for the fit"), (0.19, "held_out_curves", ORANGE, "curves held out")):
        ax.bar(x + shift, fit[key], 0.35, color=color, label=label)
        for i, y in zip(x, fit[key]):
            ax.text(i + shift, y + 1.5, f"{y:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, fit["models"], fontsize=9)
    ax.set_ylabel("mean relative error (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    save(fig, ax, fit_out)

    fig, ax = plt.subplots(figsize=(5.2, 3.3), dpi=170)
    for key, color in (("friction 0.5", ORANGE), ("frictionless", BLUE)):
        f = np.array(force[key])
        ax.axhspan(0.95 * f.mean(), 1.05 * f.mean(), color=color, alpha=0.12, lw=0)
        ax.plot(force["grid_spacing_mm"], f, "-o", color=color, lw=2, ms=6)
        ax.text(1.5, f.max() + 0.12, key, ha="center", fontsize=9.5, color=INK)
    ax.invert_xaxis()
    ax.set_xticks(force["grid_spacing_mm"])
    ax.set_xlabel("grid spacing (mm), finer to the right")
    ax.set_ylabel("force at 50 % compression (N)")
    ax.set_ylim(0, 4.2)
    save(fig, ax, grid_out)


def rate_figure(out, rates=("1", "1.5", "2", "2.4")):
    """Success against the turn rate, same pieces everywhere, 95 % intervals."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=170)
    for name, color, label, y, shift in (("feedback_predict", BLUE, "camera feedback + springback prediction", 86, 0.012), ("fixed", ORANGE, "fixed program", 42, -0.012)):
        d = [load(f"s240_{name}_rate{r}") for r in rates]
        x, k, n = np.array(rates, float) + shift, np.array([v["ok"].sum() for v in d]), len(d[0]["ok"])
        lo, hi = np.array([wilson(v, n) for v in k]).T
        ax.errorbar(x, 100 * k / n, 100 * np.array([k / n - lo, hi - k / n]), fmt="o-", color=color, lw=2, ms=6, elinewidth=1.2, capsize=3)
        ax.text(0.98, y, label, color=INK, fontsize=9.5)
        for a, v in zip(x, k):
            ax.text(a + 0.025, 100 * v / n - 5.5, f"{v}", color=INK, fontsize=9)
    ax.set_xlim(0.9, 2.55)
    ax.set_xticks([float(r) for r in rates])
    ax.set_xlabel("turn rate (turns/s)")
    ax.set_ylabel("success (%), counts out of 64")
    ax.set_ylim(0, 100)
    save(fig, ax, out)


def tack_figure(out):
    """Curved gripper in real contact: turning and letting go against the tack of its jaws."""
    d = json.loads((HERE / "results" / "gripper_tack.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), dpi=170)
    for grid, color, style in (("2mm", BLUE, "o-"), ("3mm", ORANGE, "s--")):
        rows = d["grids"][grid]
        axes[0].plot(d["tack_Pa"], [100 * np.mean([p["share"] for p in v]) for v in rows], style, color=color, lw=2, ms=6)
        axes[1].plot(d["tack_Pa"], [sum(p["free"] for p in v) for v in rows], style, color=color, lw=2, ms=6, label=f"{grid[0]} mm grid")
    axes[0].set_ylabel("gripper turn that reaches the dough (%)")
    axes[1].set_ylabel("pieces free at both ends (of 8)")
    axes[0].set_ylim(0, 105)
    axes[1].set_ylim(-0.3, 8.5)
    axes[1].legend(frameon=False, loc="lower left", labelcolor=INK)
    for ax in axes:
        ax.set_xticks(d["tack_Pa"])
        ax.set_xlabel("tack between dough and gripper (Pa)")
        ax.grid(axis="y", color=GRID, lw=0.7)
    save(fig, axes[0], out)


def save(fig, ax, out):
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    print("Seed 200, first settings")
    table(["s200_fixed", "s200_one_look", "s200_feedback", "s200_feedback_predict_v1"], "s200_feedback")
    print("Seed 220, final settings")
    table(["s220_fixed", "s220_fixed_same_motion", "s220_one_look", "s220_one_look_same_motion", "s220_feedback", "s220_feedback_predict"], "s220_feedback_predict")
    print("Seed 240, four turn rates")
    for rate in ("1", "1.5", "2", "2.4"):
        table([f"s240_fixed_rate{rate}", f"s240_feedback_predict_rate{rate}"], f"s240_feedback_predict_rate{rate}")
    slip_figure(("s220_fixed", "Fixed program"), ("s220_feedback_predict", "Camera feedback + springback prediction"), HERE / "figures" / "fig_slip.png")
    verification_figures(HERE / "figures" / "fig_material_fit.png", HERE / "figures" / "fig_grid_force.png")
    rate_figure(HERE / "figures" / "fig_turn_rate.png")
    tack_figure(HERE / "figures" / "fig_gripper_tack.png")
