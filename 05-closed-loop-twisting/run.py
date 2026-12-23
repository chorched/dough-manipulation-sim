"""Run one controller on a batch of random dough pieces and save every result.

    python run.py --ctrl feedback_predict --seed 220 --n 64          # the reported run, 13 min on an RTX 5070 Ti laptop
    python run.py --ctrl fixed --seed 1 --n 8 --mass-scale 4         # quick look
    python run.py --ctrl fixed --n 1 --dx 0.006 --mass-scale 100 --device cpu     # only checks the installation
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

import controllers
import env as E

CRITERIA = ("intact", "no_arch", "even_diameter", "even_pitch", "no_pass", "seam", "total")


def episode(env, pieces, ctrl, par):
    """One batch. Returns one result per piece and the observations of every decision."""
    o, mem, trace = env.reset(pieces), {}, []
    for _ in range(E.STEPS):
        o = env.step(ctrl(o, mem, **par))
        trace.append({k: v.tolist() for k, v in o.items()} | dict(true=env.turned.tolist()))
    return env.finish(), trace


def summary(rows):
    turns = np.array([r["metrics"]["turns"] for r in rows], float)
    fails = {k: int(sum(not r["ok"].get(k, False) for r in rows)) for k in CRITERIA}
    return dict(ok=int(sum(r["success"] for r in rows)), n=len(rows), fails=fails, turns=float(np.nanmean(turns)), std=float(np.nanstd(turns)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctrl", choices=controllers.ALL, default="feedback_predict")
    ap.add_argument("--seed", type=int, default=220)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--decisions", type=int, default=E.STEPS, help="decisions of 0.2 s per piece; slower turning needs more")
    ap.add_argument("--dx", type=float, default=0.003, help="grid spacing [m]")
    ap.add_argument("--mass-scale", type=float, default=1.0, help="4 is about 2.5 times faster, for tuning only")
    ap.add_argument("--cfl", type=float, default=0.24)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--set", nargs="*", default=[], help="controller parameters, for example turns=3.3 feed=0.3")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    wp.config.quiet = True
    E.STEPS = a.decisions
    pieces = E.sample_pieces(np.random.default_rng(a.seed), a.n)
    par = {k: float(v) for k, v in (s.split("=") for s in a.set)}
    rows, trace, start = [], [], time.time()
    for i in range(0, a.n, a.batch):
        part = np.arange(i, min(i + a.batch, a.n))
        env = E.TwistEnv(len(part), dx=a.dx, mass_scale=a.mass_scale, cfl=a.cfl, device=a.device)
        r, t = episode(env, E.take(pieces, part), controllers.ALL[a.ctrl], par)
        rows += r
        trace.append(t)
    s = summary(rows)
    print(f"{a.ctrl}, seed {a.seed}: {s['ok']}/{s['n']} succeed, {s['turns']:.2f} +- {s['std']:.2f} turns, failed criteria {s['fails']}, {time.time() - start:.0f} s")
    out = a.out or Path(f"runs/{a.ctrl}_s{a.seed}_n{a.n}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    info = dict(ctrl=a.ctrl, seed=a.seed, decisions=a.decisions, dx=a.dx, mass_scale=a.mass_scale, cfl=a.cfl, warp=wp.__version__)
    out.write_text(json.dumps(dict(run=info, par=par, summary=s, pieces={k: v.tolist() for k, v in pieces.items()}, rows=rows, trace=trace)))


if __name__ == "__main__":
    main()
