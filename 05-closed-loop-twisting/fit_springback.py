"""Springback model of controllers.feedback_predict: ridge regression from one camera and encoder reading to the turns
that the piece loses after release.

    python fit_springback.py collect        # 320 random pieces with random settings, about 35 min on an RTX 5070 Ti laptop
    python fit_springback.py fit            # seconds; writes springback.npz
"""
import argparse
from pathlib import Path

import numpy as np

from controllers import FEATURES, MODEL_FILE, quadratic

DATA = Path(__file__).with_name("results") / "springback_data.npz"
RIDGE = 10.0


def collect(n=320, batch=64, seed=300, mass_scale=4.0):
    """Side effects: GPU, writes DATA."""
    import controllers
    import env as E
    rng = np.random.default_rng(seed)
    pieces = E.sample_pieces(rng, n)
    par = dict(turns=rng.uniform(2.8, 3.6, n), rate=rng.uniform(1.4, 2.5, n), feed=rng.uniform(0.0, 0.6, n),
               lift=rng.uniform(0.0, 0.012, n), slow=rng.uniform(0.5, 1.0, n))
    env, obs, end = E.TwistEnv(batch, mass_scale=mass_scale, cfl=0.3), [], []
    for i in range(0, n, batch):
        part = np.arange(i, i + batch)
        o, mem, seen = env.reset(E.take(pieces, part)), {}, []
        for _ in range(E.STEPS):
            o = env.step(controllers.feedback(o, mem, **{k: v[part] for k, v in par.items()}))
            seen.append(np.stack([o[k] for k in FEATURES], 1))
        rows = env.finish()
        obs.append(np.stack(seen, 1))
        end += [[r["metrics"].get(k, np.nan) for k in ("turns", "true", "conn", "dev")] for r in rows]
        print(f"{i + batch}/{n}", flush=True)
    np.savez_compressed(DATA, obs=np.concatenate(obs), **dict(zip(("turns", "turned", "conn", "dev"), np.array(end).T)))


def fit():
    """Weights from every reading in the second half of the motion that lies within 0.8 turns of the end. The pieces, not
    the readings, are split for cross-validation."""
    d = np.load(DATA)
    back = d["turned"] - d["turns"]
    usable = np.isfinite(back) & (d["conn"] >= 0.98) & (d["dev"] < 3.0) & (np.abs(back) < 0.9)
    seen = d["obs"][:, :, FEATURES.index("turns")]
    use = usable[:, None] & (seen[:, -1:] - seen < 0.8)
    use[:, :5] = False
    step, piece = np.nonzero(use.T)
    X, y = d["obs"][piece, step], back[piece]
    mean, std = X.mean(0), X.std(0) + 1e-9
    F = quadratic(X, mean, std)

    def solve(s):
        return np.linalg.solve(F[s].T @ F[s] + RIDGE * np.eye(F.shape[1]), F[s].T @ y[s])
    predicted = np.zeros(len(y))
    for k in range(8):
        held_out = piece % 8 == k
        predicted[held_out] = F[held_out] @ solve(~held_out)
    print(f"{len(y)} readings of {len(set(piece))} pieces: springback varies by {y.std():.3f} turns, "
          f"cross-validated error {np.std(y - predicted):.3f} turns")
    return dict(weights=solve(np.ones(len(y), bool)), mean=mean, std=std)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=("collect", "fit"))
    if ap.parse_args().job == "collect":
        collect()
    else:
        np.savez(MODEL_FILE, **fit())
