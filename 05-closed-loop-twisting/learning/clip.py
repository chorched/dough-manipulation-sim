"""Record one piece of the exam under the published rule and under PPO, with the disturbances of the exam, and render both.
Simulation only.

    python clip.py record --out clip.npz                 GPU, a few minutes
    python clip.py render clip.npz --mp4 learned.mp4     CPU, needs the packages of ../video.py

The piece is chosen by a rule, not by looks, and it is no typical result: among the pieces of the exam that PPO got right and on
which the published rule missed the turn tolerance, the one with the median turn error of the rule."""
import argparse
import json
from pathlib import Path

import numpy as np

import disturbances as X
import env as E
import policies as P
import video as V

SEED, N = 740, 192
NAMES = dict(published_rule="Published hand-written rule", ppo="Learned policy (PPO)")


def choose():
    """(piece, how many pieces it was chosen from)."""
    rule, ppo = (json.loads((X.HERE / "results" / f"s{SEED}_{k}.json").read_text())["rows"] for k in ("published_rule", "ppo_seed1"))
    error = np.array([abs(r["metrics"]["turns"] - P.TARGET) for r in rule])
    pool = np.flatnonzero([p["success"] and not r["ok"]["total"] for r, p in zip(rule, ppo)])
    return int(pool[np.argsort(error[pool])[(len(pool) - 1) // 2]]), len(pool)


def record(out, **sim):
    """Side effects: GPU, writes `out`."""
    from exam import DisturbedEnv, episode

    class Watched(DisturbedEnv):
        """Remembers the turns that the controller was given, nan if the image was lost."""
        given = np.array([np.nan])

        def step(self, action):
            o = super().step(action)
            self.given = o["turns"]
            return o

    E.STEPS = X.STEPS
    rng, (piece, pool) = np.random.default_rng(SEED), choose()
    pieces, d = E.sample_pieces(rng, N), X.draw(rng, N)
    data = dict(piece=piece, strand=V.S.lying_pair(V.SPACING)[1])
    for name in NAMES:
        env = Watched(1, **sim)
        frames, state = V.watch(env, lambda env: env.given[0])
        row = episode(env, E.take(pieces, np.array([piece])), X.take(d, np.array([piece])), P.make(name))[0]
        data |= {f"{name}_x": np.stack(frames), f"{name}_state": np.array(state), f"{name}_turns": row["metrics"]["turns"]}
        print(f"piece {piece}, one of {pool}, {name}: {row['metrics']['turns']:.3f} turns, success {row['success']}, {row['ok']}", flush=True)
    np.savez_compressed(out, **data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="job", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", type=Path, default=Path("clip.npz"))
    r.add_argument("--dx", type=float, default=0.003, help="grid spacing [m]")
    r.add_argument("--mass-scale", type=float, default=1.0)
    r.add_argument("--device", default="cuda:0")
    v = sub.add_parser("render")
    v.add_argument("clip", type=Path)
    v.add_argument("--gif", type=Path)
    v.add_argument("--mp4", type=Path)
    v.add_argument("--still", type=Path)
    a = ap.parse_args()
    if a.job == "record":
        record(a.out, dx=a.dx, mass_scale=a.mass_scale, device=a.device)
    else:
        V.render(a.clip, a.gif, a.mp4, a.still, names=NAMES, cameras=tuple(NAMES))


if __name__ == "__main__":
    main()
