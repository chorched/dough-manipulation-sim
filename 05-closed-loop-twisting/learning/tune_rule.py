"""Tune the settings of the stronger rule with CMA-ES on the fast model: same pieces, disturbances and reward as the policies get.
Simulation only. Usage: python tune_rule.py            25 generations, about 35 min on a CPU, writes runs/stronger_rule.json"""
import argparse
import json

import numpy as np

import disturbances as X
import env as E
import fast_model as F

BOX = dict(target=(2.6, 3.0), rate=(1.2, 2.5), feed=(0.0, 0.7), lift=(0.0, 0.012), slow=(0.4, 1.0), look=(1.0, 2.6), brake=(1.0, 4.0), back=(0.5, 1.5))


def main():
    import cma
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generations", type=int, default=25)
    ap.add_argument("--n", type=int, default=600, help="pieces per candidate")
    a = ap.parse_args()
    model, (lo, hi) = F.load(), np.array(list(BOX.values())).T
    settings = lambda u: dict(zip(BOX, (lo + np.clip(u, 0, 1) * (hi - lo)).tolist()))
    x0 = np.clip((np.array([X.PUBLISHED[k] for k in BOX]) - lo) / (hi - lo), 0.02, 0.98)
    search = cma.CMAEvolutionStrategy(x0, 0.2, dict(bounds=[0, 1], popsize=10, seed=1, verbose=-9))
    for g in range(a.generations):
        rng = np.random.default_rng(50_000 + g)
        pieces, d, U = E.sample_pieces(rng, a.n), X.draw(rng, a.n), search.ask()            # one generation, same pieces for every candidate
        results = [F.rollout(F.FastTwist(model, 1.0, g), pieces, d, X.Rule(settings(u), turn_filter=X.CountFilter)) for u in U]
        search.tell(U, [-float(F.reward(r).mean()) for r in results])
        print(f"generation {g}: success on the fast model {np.mean([r[1].mean() for r in results]):.3f}", flush=True)
    out = X.HERE / "runs" / "stronger_rule.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(settings(search.result.xfavorite), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
