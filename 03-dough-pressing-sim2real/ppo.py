"""PPO (own implementation, PyTorch) for the dough press task. Rollouts in parallel CPU workers (MuJoCo).
usage: DR=full SEED=0 ITERS=150 python ppo.py"""

import os, sys, json, time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, torch, torch.nn as nn, multiprocessing as mp

torch.set_num_threads(1)
from env import PressEnv

DR = os.environ.get("DR", "full")
SEED = int(os.environ.get("SEED", 0))
ITERS = int(os.environ.get("ITERS", 150))
NW = int(os.environ.get("NW", 4))
EPW = int(os.environ.get("EPW", 16))
TAG = os.environ.get("TAG", f"{DR}_s{SEED}")


class AC(nn.Module):
    def __init__(s, n=PressEnv.OBS, na=2):
        super().__init__()
        s.pi = nn.Sequential(nn.Linear(n, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, na))
        s.vf = nn.Sequential(nn.Linear(n, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
        s.logstd = nn.Parameter(torch.tensor([-0.7, -0.7]))
        with torch.no_grad():  # start by pressing slowly and NOT releasing, so early episodes see contact
            s.pi[-1].weight.mul_(0.1)
            s.pi[-1].bias.copy_(torch.tensor([0.4, -1.0]))

    def dist(s, o):
        return torch.distributions.Normal(s.pi(o), s.logstd.exp())

    def act(s, o, det=True):
        with torch.no_grad():
            d = s.dist(torch.as_tensor(o).unsqueeze(0))
            a = d.mean if det else d.sample()
        return a[0].numpy()


_env = None
_ac = None


def _init(fid, dr, seed):
    global _env, _ac
    torch.set_num_threads(1)
    _env = PressEnv(fid, dr, seed)
    _ac = AC()


def _collect(args):
    sd, n, det = args
    _ac.load_state_dict(sd)
    eps = []
    for _ in range(n):
        o = _env.reset()
        O, A, LP, R = [], [], [], []
        done = False
        while not done:
            ot = torch.as_tensor(o)
            with torch.no_grad():
                d = _ac.dist(ot)
                a = d.mean if det else d.sample()
                lp = d.log_prob(a).sum()
            o, r, done, info = _env.step(a.numpy())
            O.append(ot)
            A.append(a)
            LP.append(lp)
            R.append(r)
        eps.append(
            (torch.stack(O), torch.stack(A), torch.stack(LP), torch.tensor(R, dtype=torch.float32), info, dict(_env.p))
        )
    return eps


def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    ac = AC()
    opt = torch.optim.Adam(ac.parameters(), 3e-4)
    log = []
    it0 = 0
    if os.environ.get("INIT"):
        ac.load_state_dict(torch.load(os.environ["INIT"]))
    if os.environ.get("RESUME"):
        ac.load_state_dict(torch.load(f"policies/ppo_{TAG}.pt"))
        log = json.load(open(f"logs/ppo_log_{TAG}.json"))
        it0 = log[-1]["it"] + 1
    ctx = mp.get_context("fork")
    pools = [ctx.Pool(1, initializer=_init, initargs=("sim", DR, 1000 * SEED + w)) for w in range(NW)]
    t0 = time.time()
    for it in range(it0, ITERS):
        sd = {k: v.clone() for k, v in ac.state_dict().items()}
        res = [p.apply_async(_collect, ((sd, EPW, False),)) for p in pools]
        eps = [e for r in res for e in r.get()]
        Ob, Ab, LPb, ADV, RET = [], [], [], [], []
        with torch.no_grad():
            for O, A, LP, R, info, _ in eps:
                V = ac.vf(O).squeeze(-1)
                T = len(R)
                adv = torch.zeros(T)
                last = 0.0
                for k in reversed(range(T)):
                    nv = V[k + 1] if k + 1 < T else 0.0
                    delta = R[k] + 0.99 * nv - V[k]
                    last = delta + 0.99 * 0.95 * last
                    adv[k] = last
                Ob.append(O)
                Ab.append(A)
                LPb.append(LP)
                ADV.append(adv)
                RET.append(adv + V)
        Ob, Ab, LPb, ADV, RET = map(torch.cat, (Ob, Ab, LPb, ADV, RET))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for ep in range(10):
            idx = torch.randperm(len(Ob))
            for j in range(0, len(Ob), 256):
                b = idx[j : j + 256]
                d = ac.dist(Ob[b])
                ratio = (d.log_prob(Ab[b]).sum(-1) - LPb[b]).exp()
                l1 = -torch.min(ratio * ADV[b], ratio.clamp(0.8, 1.2) * ADV[b]).mean()
                l2 = ((ac.vf(Ob[b]).squeeze(-1) - RET[b]) ** 2).mean()
                loss = l1 + 0.5 * l2 - 0.002 * d.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()
        infos = [e[4] for e in eps]
        errs = np.array([i["err"] for i in infos], float)
        rec = dict(
            it=it,
            steps=int(len(Ob)),
            ret=float(np.mean([e[3].sum() for e in eps])),
            success=float(np.mean([i["ok"] for i in infos])),
            mae=float(np.nanmean(np.abs(errs))),
            abort=float(np.mean([i["abort"] for i in infos])),
            t=float(np.mean([i["t"] for i in infos])),
            std=[round(float(x), 3) for x in ac.logstd.detach().exp()],
            wall=round(time.time() - t0),
        )
        log.append(rec)
        if it % 5 == 0 or it == ITERS - 1:
            print(rec, flush=True)
        if it % 25 == 0 or it == ITERS - 1:
            torch.save(ac.state_dict(), f"policies/ppo_{TAG}.pt")
            json.dump(log, open(f"logs/ppo_log_{TAG}.json", "w"))
    for p in pools:
        p.close()


if __name__ == "__main__":
    train()
