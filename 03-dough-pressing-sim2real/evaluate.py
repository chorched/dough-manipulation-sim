"""Evaluate controllers on: sim nominal, sim with randomisation (in-distribution), sim wide (out-of-distribution
material), and the 'real plant' stand-in = per-tetrahedron FEM (433 DOF) + latency + sensor noise + servo gain error.
usage: python evaluate.py <set> <controller...>   -> writes eval_<set>_<ctrl>.json"""

import os, sys, json

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, torch, multiprocessing as mp

torch.set_num_threads(1)
from env import PressEnv, sample_params
from baselines import Naive, TwoStroke, summarize
from ppo import AC

SETS = {
    "nominal": ("sim", "none", 60),
    "sim_dr": ("sim", "full", 200),
    "sim_wide": ("sim", "wide", 200),
    "sim_calib": ("sim", "calib", 200),
    "real": ("full", "full", 100),
    "real_wide": ("full", "wide", 60),
}


def make_ctrl(name):
    if name == "naive":
        return Naive()
    if name.startswith("offset"):
        return Naive(float(name[6:]))
    if name == "twostroke":
        return TwoStroke()
    ac = AC()
    ac.load_state_dict(torch.load(f"policies/ppo_{name}.pt"))

    class P:
        def reset(s):
            pass

        def act(s, o):
            return ac.act(o)

    return P()


def job(args):
    setname, ctrl, idx = args
    fid, dr, n = SETS[setname]
    rng = np.random.default_rng(12345)
    plist = [sample_params(rng, dr) for _ in range(n)]
    tg = rng.uniform(0.80, 0.92, n)
    if setname.startswith("real"):
        for p in plist:
            p["lat"] = max(p["lat"], 1)  # real cell: at least one control period of delay
    r2r = ctrl.endswith("+r2r")
    ctrl = ctrl.replace("+r2r", "")
    env = PressEnv(fid, dr, seed=777 + idx)
    c = make_ctrl(ctrl)
    out = []
    bias = 0.0
    # run-to-run (EWMA) correction: the thickness gauge after each piece shifts the commanded target of the next one
    for i in range(idx, n, 4):
        env.next_shift = bias / 1e3 / 0.0375 if r2r else 0.0  # mm -> compression units (h0 ~ 37.5 mm)
        o = env.reset(params=dict(plist[i]), target_ratio=float(tg[i]))
        c.reset()
        done = False
        while not done:
            o, r, done, info = env.step(c.act(o))
        if r2r and np.isfinite(info["err"]):
            bias += 0.3 * info["err"]  # integral run-to-run update, gain 0.3
        info = dict(info)
        info.update(i=i, young=plist[i]["young"], yld=plist[i]["yld"])
        out.append(info)
    return out


if __name__ == "__main__":
    setname = sys.argv[1]
    with mp.get_context("fork").Pool(4) as pool:
        for ctrl in sys.argv[2:]:
            res = [r for part in pool.map(job, [(setname, ctrl, k) for k in range(4)]) for r in part]
            s = summarize(res)
            s.update(set=setname, ctrl=ctrl)
            json.dump(dict(summary=s, eps=res), open(f"evals/eval_{setname}_{ctrl}.json", "w"), default=float)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)
