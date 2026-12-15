"""Real-to-sim calibration (system identification) from a few logged presses on the 'real plant'.
Each calibration piece gets one standard probe press (to 15 % compression at 20 mm/s, release, measure height).
Features = force at 5/10/15 % compression + springback. For every real piece we find the training-sim material
(E, yield) that reproduces those features (grid search + local refine). The identified set defines the
calibrated randomisation range for retraining."""

import os, sys, json

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, multiprocessing as mp
from env import PressEnv, sample_params

CP = np.array([0.05, 0.10, 0.15])


def probe(env, params, ratio=0.85):
    o = env.reset(params=dict(params), target_ratio=ratio)
    cs, Fs = [], []
    done = False
    while not done:
        c = o[1] / 5
        a = np.array([0.67, -1.0]) if c < 0.15 else np.array([0.0, 1.0])
        o, r, done, info = env.step(a)
        cs.append(o[1] / 5)
        Fs.append(o[3] * 20)
    cs, Fs = np.array(cs[:-1]), np.array(Fs[:-1])
    hf = info["err"] / 1e3 + env.htgt
    sb = (hf - (1 - 0.15) * env.h0m) * 1e3  # springback relative to the commanded depth, mm
    Fi = np.interp(CP, cs, Fs)
    return np.r_[Fi, sb]


def feat_err(f, g):
    if not np.all(np.isfinite(g)):
        return np.inf
    return np.sum(((f[:3] - g[:3]) / 2.0) ** 2) + ((f[3] - g[3]) / 0.15) ** 2  # 2 N force, 0.15 mm springback scales


def real_job(k):
    rng = np.random.default_rng(4242 + k)  # calibration pieces: disjoint from evaluation pieces
    p = sample_params(rng, "full")
    p["lat"] = max(p["lat"], 1)
    env = PressEnv("full", "full", seed=k)
    return dict(true=p, f=probe(env, p).tolist())


GE = np.exp(np.linspace(np.log(1.5e4), np.log(2.4e5), 13))
GY = np.linspace(0.01, 0.10, 13)


def sim_grid_job(i):
    env = PressEnv("sim", "none", seed=i)
    out = []
    for y in GY:
        p = dict(sample_params(np.random.default_rng(0), "none"))
        p.update(young=float(GE[i]), yld=float(y))
        out.append(probe(env, p).tolist())
    return out


if __name__ == "__main__":
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    with mp.get_context("fork").Pool(4) as pool:
        real = pool.map(real_job, range(K))
        grid = np.array(pool.map(sim_grid_job, range(len(GE))))  # (nE, nY, 4)
    ident = []
    for r in real:
        f = np.array(r["f"])
        err = np.array([[feat_err(f, grid[i, j]) for j in range(len(GY))] for i in range(len(GE))])
        i, j = np.unravel_index(err.argmin(), err.shape)
        ident.append(
            dict(
                true_E=r["true"]["young"],
                true_y=r["true"]["yld"],
                id_E=float(GE[i]),
                id_y=float(GY[j]),
                fit=float(err[i, j]),
                f=r["f"],
                f_sim=grid[i, j].tolist(),
            )
        )
        print(
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ident[-1].items() if k not in ("f", "f_sim")},
            np.round(r["f"], 2),
            np.round(grid[i, j], 2),
            flush=True,
        )
    json.dump(dict(ident=ident, grid=grid.tolist(), GE=GE.tolist(), GY=GY.tolist()), open("calib.json", "w"))
    lE = np.log([d["id_E"] for d in ident])
    Y = np.array([d["id_y"] for d in ident])
    print("identified sim E range", np.exp(lE.min()), np.exp(lE.max()), "yield range", Y.min(), Y.max())
    print(
        "ratio id_E/true_E median",
        np.median([d["id_E"] / d["true_E"] for d in ident]),
        "id_y/true_y median",
        np.median([d["id_y"] / d["true_y"] for d in ident]),
    )
