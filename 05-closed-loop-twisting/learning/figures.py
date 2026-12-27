"""Tables of both rounds and the figure, from results/ and data/. Usage: python figures.py            seconds, no GPU"""
import importlib.util
import json

import matplotlib.pyplot as plt
import numpy as np

import disturbances as X
import fast_model as F

_spec = importlib.util.spec_from_file_location("study_figures", X.HERE.parent / "figures.py")      # colours and statistics of the main study
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

LABELS = dict(published_rule="published rule", stronger_rule="stronger hand-written rule", ppo="PPO", cloning="behaviour cloning", diffusion="diffusion policy")
DEPTH = dict(counting_rule="strong rule with counting network", depth="diffusion policy on depth images")          # exam without errors in the counted turns


SEEDS = (0, 1, 2)                                                       # training seeds of the learned policies


def runs(name):
    """Result files of a controller in the second round: one for a rule, one per training seed for a learned policy."""
    return [name] if name.endswith("rule") else [f"{name}_seed{s}" for s in SEEDS]


def load(name):
    return np.array([r["success"] for r in json.loads((X.HERE / "results" / f"{name}.json").read_text())["rows"]])


def table(prefix, names, reference="published_rule"):
    ref = load(prefix + reference)
    for name in names:
        ok = load(prefix + name)
        lo, hi = M.wilson(ok.sum(), len(ok))
        x, y, p = M.mcnemar(ok, ref)
        print(f"  {name:28s} {ok.sum():3d}/{len(ok)}  95 % {lo:.0%}-{hi:.0%}  against {reference}: {x} only here, {y} only there, p = {p:.2g}")


def miscounts(low=2.45, high=2.9):
    """Images of tight twists: distance the grippers have closed [cm], and whether half a turn or a whole turn too many was counted."""
    x, kind = F.tables(dict(np.load(X.HERE / "data" / "episodes.npz")))[2][:2]
    s = (x[:, 9] > low) & (x[:, 9] < high)
    return 100 * x[s, 14], kind[s] >= 2


def figure(out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.6), dpi=170, gridspec_kw=dict(width_ratios=(1.25, 1)))
    names = LABELS | DEPTH
    place = {name: len(names) - i - (0.6 if name in DEPTH else 0) for i, name in enumerate(names)}
    for name, y in place.items():
        results = [load("s740_" + run) for run in runs(name)]
        color = M.ORANGE if name.endswith("rule") else M.BLUE
        for ok, shift in zip(results, (0.24, 0, -0.24) if len(results) > 1 else (0,)):
            k, n = ok.sum(), len(ok)
            lo, hi = M.wilson(k, n)
            a.errorbar(100 * k / n, y + shift, xerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], fmt="o", color=color, ms=6 if len(results) > 1 else 8, lw=1.6, capsize=2)
        a.text(94, y, ", ".join(str(ok.sum()) for ok in results), va="center", fontsize=9.5, color=M.INK)
    a.set_yticks(list(place.values()), list(names.values()), color=M.INK)
    a.axhline(place["counting_rule"] + 0.8, color=M.MUTED, lw=0.8, ls=(0, (4, 3)))
    a.set_xlim(40, 117)
    a.set_xticks(range(40, 101, 10))
    a.set_ylim(-0.2, len(names) + 0.6)
    a.set_xlabel("success (%), counts out of 192, 95 % intervals")
    a.set_title("Exam in the MPM simulator", loc="left", fontsize=10.5, color=M.INK)
    a.grid(axis="x", color=M.GRID, lw=0.7)
    closed, many = miscounts()
    edges = np.array([0, 2, 2.5, 3, 3.5, 4, 8])
    share = [100 * many[(closed >= lo) & (closed < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
    b.bar(range(len(share)), share, 0.7, color=M.BLUE)
    for i, v in enumerate(share):
        b.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color=M.INK)
    b.set_xticks(range(len(share)), ["< 2", "2–2.5", "2.5–3", "3–3.5", "3.5–4", "> 4"], fontsize=9)
    b.set_xlabel("distance the grippers have closed (cm)")
    b.set_ylabel("images with too many turns (%)")
    b.set_ylim(0, 85)
    b.set_title("Miscounts on short, tight twists", loc="left", fontsize=10.5, color=M.INK)
    b.grid(axis="y", color=M.GRID, lw=0.7)
    for ax in (a, b):
        ax.set_axisbelow(True)
    fig.text(0.01, 0.005, f"Simulation. Left: the same 192 pieces for all; orange: hand-written, blue: learned, one dot per training seed.\nBelow the dashed line: networks read the depth image itself; no errors were added to the counted turns, but 20 ms of delay.\nRight: {len(many)} images of 2.45–2.9 turns.", fontsize=8, color=M.MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    print("First round, seed 720 (teacher: knows the true turns)")
    table("s720_first_round_", ["published_rule", "stronger_rule", "ppo", "cloning_demonstrations_only", "cloning", "diffusion", "teacher"])
    print("Second round, seed 740")
    table("s740_", [run for name in LABELS for run in runs(name)])
    for name in ("ppo", "cloning", "diffusion"):
        k = [load("s740_" + run).sum() for run in runs(name)]
        print(f"  {name}: mean of the {len(k)} training seeds {np.mean(k):.1f} of 192 ({np.mean(k) / 192:.0%})")
    print("The same against the stronger rule")
    table("s740_", [run for name in ("ppo", "cloning", "diffusion") for run in runs(name)], "stronger_rule")
    print("Depth images, seed 740: without errors in the counted turns, 20 ms more delay")
    depth = [run for name in DEPTH for run in runs(name)]
    for reference in ("published_rule", "stronger_rule", "counting_rule"):
        table("s740_", [run for run in depth if run != reference], reference)
    mean = np.mean([load("s740_" + run) for run in runs("depth")], 0)
    for reference in ("stronger_rule", "counting_rule"):
        gap = mean - load("s740_" + reference)
        half = 1.96 * gap.std(ddof=1) / np.sqrt(len(gap))
        print(f"  mean of the 3 training seeds {mean.mean():.1%}, minus {reference}: {gap.mean():+.1%}, 95 % interval {gap.mean() - half:+.1%} to {gap.mean() + half:+.1%}")
    figure(X.HERE.parent / "figures" / "fig_learning.png")
