import os, numpy as np, torch, json, glob

torch.set_num_threads(1)
from imitate import evaluate, expert_action, HIST
from env import VMAX
from ppo import AC

res = {}


def rate(v):
    return lambda o, env, st: np.full(env.B, v / VMAX * 2 - 1)


def sloop(f, k=1e-5):
    def a(o, env, st):
        sig = o[:, -3] * env.sb_prior  # latest obs, sigma/sb_prior column
        v = np.clip(k * (f * env.sb_prior - sig), 0, VMAX)
        return v / VMAX * 2 - 1

    return a


for v in [0.03, 0.04, 0.06]:
    res[f"fixed {v*100:.0f} cm/s"] = evaluate(rate(v))
for f in [0.7, 0.8]:
    res[f"stress loop x{f}"] = evaluate(sloop(f))
res["expert (privileged)"] = evaluate(lambda o, env, st: expert_action(env, st))
for fpath in sorted(glob.glob("policies/ppo_s*_tear*.pt")):
    ac = AC()
    ac.load_state_dict(torch.load(fpath))
    res["PPO " + os.path.basename(fpath)[4:-3]] = evaluate(
        lambda o, env, st, ac=ac: ac.dist(torch.as_tensor(o[:, -5:])).mean.detach().numpy()
    )
for k, v in res.items():
    print(f"{k:28s} success {v['success']*100:5.1f}%  torn {v['torn']*100:4.1f}%  t {v['t']:.2f}s")
json.dump(res, open("unified_results.json", "w"))
