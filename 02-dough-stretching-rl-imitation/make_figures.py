"""Summary figures for the stretching study, drawn from the saved result files (no simulation).

usage: python make_figures.py  -> fig_methods.png, fig_batch_spread.png
"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAMILY_COLOUR = {
    "fixed program": "#9c9c9c",
    "stress feedback": "#257de0",
    "PPO (RL)": "#f47230",
    "imitation": "#00b894",
    "privileged demonstrator": "#191919",
}
TEXT = "#191919"
MUTED = "#666666"


# ---------- pure computation ----------
def method_rows(unified, imitation):
    """(label, family, failure %, mean time s) for every compared method; PPO seeds averaged."""

    def ppo(tear):
        runs = [unified[f"PPO s{s}_tear{tear}"] for s in (0, 1)]
        return np.mean([1 - r["success"] for r in runs]) * 100, np.mean([r["t"] for r in runs])

    rows = [
        ("Fixed 3 cm/s", "fixed program", (1 - unified["fixed 3 cm/s"]["success"]) * 100, unified["fixed 3 cm/s"]["t"]),
        ("Fixed 6 cm/s", "fixed program", (1 - unified["fixed 6 cm/s"]["success"]) * 100, unified["fixed 6 cm/s"]["t"]),
        (
            "Stress loop, 0.7 x strength",
            "stress feedback",
            (1 - unified["stress loop x0.7"]["success"]) * 100,
            unified["stress loop x0.7"]["t"],
        ),
        (
            "Stress loop, 0.8 x strength",
            "stress feedback",
            (1 - unified["stress loop x0.8"]["success"]) * 100,
            unified["stress loop x0.8"]["t"],
        ),
        ("PPO, tear penalty 30", "PPO (RL)", *ppo(30)),
        ("PPO, tear penalty 10", "PPO (RL)", *ppo(10)),
        (
            "Behaviour cloning, 200 demos",
            "imitation",
            (1 - imitation["BC (MSE) n=200"]["success"]) * 100,
            imitation["BC (MSE) n=200"]["t"],
        ),
        (
            "Flow matching, 200 demos",
            "imitation",
            (1 - imitation["flow matching n=200"]["success"]) * 100,
            imitation["flow matching n=200"]["t"],
        ),
        ("Demonstrator (feels true strength)", "privileged demonstrator", 0.0, unified["expert (privileged)"]["t"]),
    ]
    return rows


def spread_series(p4):
    """policy -> (spreads, tear %, time) for the four policies shown in the batch-spread figure."""
    keep = {
        "fixed 3 cm/s": "Fixed 3 cm/s",
        "fixed 6 cm/s": "Fixed 6 cm/s",
        "stress loop, prior x0.7": "Stress loop (batch prior)",
        "stress loop, online E-ID x0.8": "Stress loop + online stiffness ID",
    }
    out = {}
    for key, label in keep.items():
        rs = sorted([r for r in p4 if r["policy"] == key], key=lambda r: r["drift"])
        out[label] = ([r["drift"] for r in rs], [r["torn"] * 100 for r in rs], [r["t"] for r in rs])
    return out


# ---------- drawing (side effect: writes PNG files) ----------
def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)


def draw_methods(rows, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6), dpi=150, sharey=True, gridspec_kw=dict(width_ratios=[1.2, 1]))
    y = np.arange(len(rows))[::-1]
    for yi, (label, fam, fail, t) in zip(y, rows):
        c = FAMILY_COLOUR[fam]
        a1.barh(yi, fail, height=0.55, color=c)
        a1.text(fail + 0.3, yi, f"{fail:.1f} %", va="center", fontsize=8.5, color=TEXT)
        a2.plot([0, t], [yi, yi], color="#e6e6e6", lw=2, zorder=1)
        a2.scatter(t, yi, s=60, color=c, edgecolor="white", linewidth=2, zorder=2)
        a2.text(t + 0.25, yi, f"{t:.1f} s", va="center", fontsize=8.5, color=TEXT)
    a1.set_yticks(y)
    a1.set_yticklabels([r[0] for r in rows], fontsize=9.5, color=TEXT)
    a1.set_xlabel("pieces failed (torn or not stretched in 15 s), %", fontsize=9, color=MUTED)
    a2.set_xlabel("mean time to 2.5x length, s", fontsize=9, color=MUTED)
    a1.set_xlim(0, 15)
    a2.set_xlim(0, 12)
    for a in (a1, a2):
        style(a)
    handles = [plt.Line2D([], [], marker="s", ls="", color=c, markersize=8, label=f) for f, c in FAMILY_COLOUR.items()]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle(
        "Two-arm dough stretching: 500 identical simulated pieces per method",
        fontsize=11.5,
        x=0.02,
        ha="left",
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def draw_spread(series, path):
    colours = ["#9c9c9c", "#666666", "#257de0", "#f47230"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    for (label, (x, torn, t)), c in zip(series.items(), colours):
        a1.plot(
            x, torn, color=c, lw=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=label
        )
        a2.plot(x, t, color=c, lw=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    for a, yl in ((a1, "pieces torn, %"), (a2, "mean stretch time, s")):
        a.set_xscale("log", base=2)
        a.set_xticks([0.5, 1, 2])
        a.set_xticklabels(["0.5x", "1x", "2x"])
        a.set_xlabel("batch-to-batch material spread", fontsize=9, color=MUTED)
        a.set_ylabel(yl, fontsize=9, color=MUTED)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(colors=MUTED, labelsize=9)
        a.grid(axis="y", color="#e6e6e6")
    a1.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle(
        "Wider batch spread: the identified loop stays at 0 % torn", fontsize=11.5, x=0.02, ha="left", color=TEXT
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    unified = json.load(open("unified_results.json"))
    imitation = json.load(open("imitate_summary.json"))
    p4 = json.load(open("p4_results.json"))
    draw_methods(method_rows(unified, imitation), "fig_methods.png")
    draw_spread(spread_series(p4), "fig_batch_spread.png")


if __name__ == "__main__":
    main()
