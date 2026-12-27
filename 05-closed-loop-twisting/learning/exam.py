"""The controllers in the MPM simulator, on the same pieces with the same disturbances. Simulation only.

    python exam.py                                                    the first exam: 5 x 192 pieces, weights in weights/, 4.7 h on an RTX 5070 Ti laptop
    python exam.py --ctrl depth_seed0 depth_seed1 depth_seed2 counting_rule         the exam of the depth policy, 3.4 h
    python exam.py --ctrl ppo published_rule --n 64 --seed 1 --mass-scale 4 --cfl 0.3          a quicker look
    python exam.py --ctrl ppo --n 1 --batch 1 --dx 0.007 --mass-scale 100 --device cpu         only checks the installation
"""
import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import depth_policy as D
import disturbances as X
import env as E
import policies as P
from run import summary


class DisturbedEnv(E.TwistEnv):
    """env.TwistEnv with the disturbances of disturbances.py."""

    def reset(self, pieces, d):
        self.d = d
        o = super().reset(dict(pieces, delay=d["delay"]))
        self.grip_share = d["grip"]
        return X.observe(d, 0, o, self.counted)

    def step(self, action):
        o = super().step(X.drive(self.d, np.asarray(action, float)))
        return X.observe(self.d, self.k, o, self.counted)


def episode(env, pieces, d, controller):
    o = env.reset(pieces, d)
    controller.start(env.B)
    for _ in range(X.STEPS):
        o = env.step(controller.act(o))
    return env.finish()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctrl", nargs="+", choices=P.NAMES + D.NAMES, default=list(P.NAMES))
    ap.add_argument("--seed", type=int, default=740)
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--dx", type=float, default=0.003, help="grid spacing [m]")
    ap.add_argument("--mass-scale", type=float, default=1.0)
    ap.add_argument("--cfl", type=float, default=0.24)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=X.HERE / "runs")
    a = ap.parse_args()
    if a.n % a.batch:
        ap.error("--n must be a multiple of --batch")
    wp.config.quiet = True
    E.STEPS = X.STEPS
    rng = np.random.default_rng(a.seed)
    pieces, d = E.sample_pieces(rng, a.n), X.draw(rng, a.n)
    env = DisturbedEnv(a.batch, dx=a.dx, mass_scale=a.mass_scale, cfl=a.cfl, device=a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.ctrl:
        rows = []
        for i in range(0, a.n, a.batch):
            part = np.arange(i, i + a.batch)
            if name in D.NAMES:
                rows += episode(env, E.take(pieces, part), X.take(D.spare(d, name == "counting_rule"), part), D.make(name, env))
            else:
                rows += episode(env, E.take(pieces, part), X.take(d, part), P.make(name))
        s = summary(rows)
        print(f"{name}: {s['ok']}/{a.n} succeed, {s['turns']:.2f} +- {s['std']:.2f} turns, failed criteria {s['fails']}", flush=True)
        info = dict(ctrl=name, seed=a.seed, decisions=X.STEPS, dx=a.dx, mass_scale=a.mass_scale, cfl=a.cfl, warp=wp.__version__)
        (a.out / f"{name}_s{a.seed}_n{a.n}.json").write_text(json.dumps(dict(run=info, summary=s, rows=rows)))


if __name__ == "__main__":
    main()
