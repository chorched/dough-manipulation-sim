"""P3: learning from 'baker' demonstrations. Two demonstrator styles (bimodal):
 A = continuous stress-regulated pull; B = pull fast to 1.75x, rest 0.8 s (dough relaxes), then pull again.
The demonstrator sees the true dough strength (privileged, like a baker's feel); the student only sees
force/length history. Compare behaviour cloning (MSE) and conditional flow matching."""

import numpy as np, torch, torch.nn as nn, json, sys
from env import StretchEnv, VMAX
from rod import L0

torch.manual_seed(0)


def expert_action(env, st):
    sb = env.p["sb"]
    sig = getattr(env.env.rod, "sig_max", np.zeros(env.B))
    L = env.env.x[:, 1] - env.env.x[:, 0]
    styleB = st["style"] == 1
    v = np.clip(2.5e-5 * (0.8 * sb - sig), 0, VMAX)
    vB = np.clip(2.5e-5 * (0.9 * sb - sig), 0, VMAX)
    hit = styleB & (L >= 1.75 * L0) & np.isnan(st["t_hit"])
    st["t_hit"][hit] = env.t
    resting = styleB & ~np.isnan(st["t_hit"]) & (env.t - np.nan_to_num(st["t_hit"], nan=-9) < 0.8)
    v = np.where(styleB, np.where(resting, 0.0, vB), v)
    return v / VMAX * 2 - 1  # -> action in [-1,1]


HIST = 3


def stack_obs(buf):
    return np.concatenate(buf[-HIST:], 1)


def collect(n, seed):
    env = StretchEnv(n, seed)
    o = env.reset()
    st = dict(style=np.random.default_rng(seed).integers(0, 2, n), t_hit=np.full(n, np.nan))
    buf = [o] * HIST
    O, A, M = [], [], []
    while not env.done.all():
        a = expert_action(env, st)
        O.append(stack_obs(buf))
        A.append(a)
        M.append(~env.done.copy())
        o, r, d, info = env.step(a)
        buf.append(o)
    O = np.stack(O)
    A = np.stack(A)
    M = np.stack(M)
    return O[M], A[M], info


def evaluate(act_fn, seed=777, B=500):
    env = StretchEnv(B, seed)
    o = env.reset()
    buf = [o] * HIST
    tdone = np.full(B, np.nan)
    st = dict(style=np.zeros(B, int), t_hit=np.full(B, np.nan))
    while not env.done.all():
        a = act_fn(stack_obs(buf), env, st)
        o, r, d, info = env.step(a)
        buf.append(o)
        tdone = np.where(np.isnan(tdone) & info["newly"] & info["reached"], info["t"], tdone)
    return dict(success=float(info["reached"].mean()), torn=float(info["torn"].mean()), t=float(np.nanmean(tdone)))


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, o))


def train_bc(O, A, steps=3000):
    net = mlp(O.shape[1], 1)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    O = torch.as_tensor(O, dtype=torch.float32)
    A = torch.as_tensor(A, dtype=torch.float32)
    for s in range(steps):
        b = torch.randint(0, len(O), (512,))
        loss = ((net(O[b]).squeeze(-1) - A[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lambda o, env, st: net(torch.as_tensor(o, dtype=torch.float32)).squeeze(-1).detach().numpy()


def train_fm(O, A, steps=3000, K=10):
    """conditional flow matching: v(x_t, t | obs), x_0 ~ N(0,1), x_1 = action"""
    net = mlp(O.shape[1] + 2, 1)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    O = torch.as_tensor(O, dtype=torch.float32)
    A = torch.as_tensor(A, dtype=torch.float32)
    for s in range(steps):
        b = torch.randint(0, len(O), (512,))
        x1 = A[b]
        x0 = torch.randn_like(x1)
        t = torch.rand_like(x1)
        xt = (1 - t) * x0 + t * x1
        loss = ((net(torch.cat([O[b], xt[:, None], t[:, None]], 1)).squeeze(-1) - (x1 - x0)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    def act(o, env, st, det=False):
        o = torch.as_tensor(o, dtype=torch.float32)
        x = torch.zeros(len(o)) if det else torch.randn(len(o))
        with torch.no_grad():
            for k in range(K):
                t = torch.full((len(o),), k / K)
                x = x + net(torch.cat([o, x[:, None], t[:, None]], 1)).squeeze(-1) / K
        return x.clamp(-1, 1).numpy()

    act.det = lambda o, env, st: act(o, env, st, det=True)
    return act


if __name__ == "__main__":
    out = {}
    out["expert_A"] = evaluate(lambda o, env, st: expert_action(env, st))

    def eB(o, env, st):
        st["style"][:] = 1
        return expert_action(env, st)

    out["expert_B"] = evaluate(eB)
    print(out, flush=True)
    for n in [20, 50, 200]:
        for seed in range(3):
            O, A, _ = collect(n, 100 + seed)
            torch.manual_seed(seed)
            out[f"bc_n{n}_s{seed}"] = evaluate(train_bc(O, A))
            fm = train_fm(O, A)
            out[f"fm_n{n}_s{seed}"] = evaluate(fm)
            out[f"fmdet_n{n}_s{seed}"] = evaluate(fm.det)
            print(
                n,
                seed,
                len(O),
                out[f"bc_n{n}_s{seed}"],
                out[f"fm_n{n}_s{seed}"],
                out[f"fmdet_n{n}_s{seed}"],
                flush=True,
            )
    json.dump(out, open("imitate_results.json", "w"))
    summary = {}  # mean, lowest and highest success over the three seeds, read by make_figures.py
    for n in [20, 50, 200]:
        for label, key in [("BC (MSE)", "bc"), ("flow matching", "fm"), ("flow matching, x0=0", "fmdet")]:
            runs = [out[f"{key}_n{n}_s{seed}"] for seed in range(3)]
            s = [r["success"] for r in runs]
            summary[f"{label} n={n}"] = dict(success=np.mean(s), lo=min(s), hi=max(s), t=np.mean([r["t"] for r in runs]))
    json.dump(summary, open("imitate_summary.json", "w"))
