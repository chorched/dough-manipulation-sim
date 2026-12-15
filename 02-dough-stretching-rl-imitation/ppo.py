import numpy as np, torch, torch.nn as nn, json, sys
from env import StretchEnv
import os

SEED = int(os.environ.get("SEED", 0))
TEAR = float(os.environ.get("TEAR", 10))
torch.manual_seed(SEED)


class AC(nn.Module):
    def __init__(s, n=5):
        super().__init__()
        s.pi = nn.Sequential(nn.Linear(n, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        s.vf = nn.Sequential(nn.Linear(n, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        s.logstd = nn.Parameter(torch.full((1,), -0.5))

    def dist(s, o):
        return torch.distributions.Normal(s.pi(o).squeeze(-1), s.logstd.exp())


def rollout(env, ac, det=False):
    o = env.reset()
    O, A, LP, R, D, V = [], [], [], [], [], []
    while True:
        ot = torch.as_tensor(o)
        with torch.no_grad():
            d = ac.dist(ot)
            a = d.mean if det else d.sample()
            lp = d.log_prob(a)
            v = ac.vf(ot).squeeze(-1)
        alive = ~env.done.copy()
        o2, r, done, info = env.step(a.numpy())
        O.append(ot)
        A.append(a)
        LP.append(lp)
        R.append(torch.as_tensor(r, dtype=torch.float32))
        V.append(v)
        D.append(torch.as_tensor(alive))
        o = o2
        if done.all():
            break
    return O, A, LP, R, D, V, info


def evaluate(ac, seed=123, B=500, drift=1.0):
    env = StretchEnv(B, seed, drift)
    *_, info = rollout(env, ac, det=True)
    ok = info["reached"]
    return dict(success=float(ok.mean()), torn=float(info["torn"].mean()))


def episode_times(ac, seed=123, B=500, drift=1.0):
    env = StretchEnv(B, seed, drift)
    env.reset()
    o = env.obs()
    tdone = np.full(B, np.nan)
    while not env.done.all():
        with torch.no_grad():
            a = ac.dist(torch.as_tensor(o)).mean.numpy()
        o, r, d, info = env.step(a)
        tdone = np.where(np.isnan(tdone) & info["newly"] & info["reached"], info["t"], tdone)
    ok = info["reached"]
    return dict(success=float(ok.mean()), torn=float(info["torn"].mean()), t=float(np.nanmean(tdone)))


if __name__ == "__main__":
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    ac = AC()
    opt = torch.optim.Adam(ac.parameters(), 3e-4)
    log = []
    for it in range(iters):
        env = StretchEnv(128, seed=10000 * SEED + it, drift=1.0)
        env.tear_pen = TEAR
        O, A, LP, R, D, V, info = rollout(env, ac)
        T = len(R)
        gam, lam = 0.995, 0.95
        adv = torch.zeros(T, 128)
        last = torch.zeros(128)
        for k in reversed(range(T)):
            nv = V[k + 1] * D[k + 1] if k + 1 < T else torch.zeros(128)
            delta = R[k] + gam * nv - V[k]
            last = delta + gam * lam * (D[k + 1] if k + 1 < T else 0) * last
            adv[k] = last
        ret = adv + torch.stack(V)
        m = torch.stack(D)
        Ob = torch.stack(O)[m]
        Ab = torch.stack(A)[m]
        LPb = torch.stack(LP)[m]
        adb = adv[m]
        rb = ret[m]
        adb = (adb - adb.mean()) / (adb.std() + 1e-8)
        for ep in range(8):
            idx = torch.randperm(len(Ob))
            for j in range(0, len(Ob), 1024):
                b = idx[j : j + 1024]
                d = ac.dist(Ob[b])
                ratio = (d.log_prob(Ab[b]) - LPb[b]).exp()
                l1 = -torch.min(ratio * adb[b], ratio.clamp(0.8, 1.2) * adb[b]).mean()
                l2 = ((ac.vf(Ob[b]).squeeze(-1) - rb[b]) ** 2).mean()
                loss = l1 + 0.5 * l2 - 0.001 * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()
        if it % 10 == 0 or it == iters - 1:
            ev = episode_times(ac)
            ev["it"] = it
            ev["ret"] = float(torch.stack(R).sum(0).mean())
            log.append(ev)
            print(ev, flush=True)
    torch.save(ac.state_dict(), f"policies/ppo_s{SEED}_tear{TEAR:.0f}.pt")
    json.dump(log, open(f"logs/ppo_log_s{SEED}_tear{TEAR:.0f}.json", "w"))
