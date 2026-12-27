"""Training of the depth policy: recordings in the MPM simulator, labelled by a teacher that knows the true turns. Simulation only.

The teacher is that of train_imitation.py: the stronger rule with the true turns and the springback that the fast model expects. No
real robot has such a teacher. First 384 pieces are recorded with two versions of the published rule; then the policy drives 512 pieces
twice (DAgger) and the teacher labels what it should have done. After each recording the network trains on everything so far.

    python train_depth.py                                        recordings and training for seed 0, about 2.6 h on an RTX 5070 Ti laptop
    python train_depth.py --seed 1                               seeds 1 and 2 train on the recordings that seed 0 has made, about 0.6 h each
    python train_depth.py --rounds 4 4 4 --batch 4 --dx 0.007 --mass-scale 100 --steps 8 --device cpu --out /tmp/depth        only checks the installation, 8 min
The published weights are in weights/. A new run gives similar weights, not the same ones. The recordings (about 200 MB) are not in this
repository, and neither is the training of the counting network, from which the convolutions start (weights/counting_network.pt)."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import warp as wp

import disturbances as X                         # first: it makes the modules of ../ importable
import camera
import depth_policy as D
import env as E
import fast_model as F
import policies as P
import strands as S
import train_imitation as I
from exam import DisturbedEnv

SEEDS = (770, 970, 980)                          # dough seeds of the three recordings
TEACHER_SHARE = (0.0, 0.3, 0.0)                  # share of the decisions in which the teacher takes over from the policy
STEPS = 4000                                     # gradient steps after each recording


class VariedRule:
    """For the first recording: the rule with settings, feed and speed that change from piece to piece and during the winding."""

    def __init__(self, rng, n):
        u = rng.uniform
        self.rule = X.Rule(dict(target=u(2.6, 3.0, n), rate=u(1.3, 2.5, n), feed=u(0.05, 0.6, n), lift=u(0.0, 0.012, n), slow=u(0.5, 1.0, n), brake=u(1.2, 3.0, n)), X.PlainFilter)
        change, k = rng.integers(2, 10, (2, n)), np.arange(X.STEPS)[:, None]
        self.feed, self.rate = (np.where(k < change[i], u(a, b, n), u(a, b, n)) for i, (a, b) in enumerate(((0.2, 1.8), (0.7, 1.15))))

    def start(self, n):
        self.k = 0
        self.rule.start(n)

    def act(self, o):
        a = self.rule.act(o) * np.stack([self.rate[self.k], self.feed[self.k], np.ones(len(o["cmd"]))], 1)
        self.k += 1
        return a


class States(F.FastTwist):
    """What the teacher asks of the fast model, for pieces that move in the MPM simulator."""

    def __init__(self, model, mass_scale, pieces):
        super().__init__(model, mass_scale)
        self.h, self.n, self.path = F.hidden(pieces), len(pieces["span"]), []

    def add(self, true, cmd, lift, length):
        self.st = dict(true=true, cmd=cmd, lift=lift, length=length)
        self.path.append(self.st)
        self.k = len(self.path) - 1


# ---------------------------------------------------------------- recordings
def record(env, model, par, seed, n, net=None, share=0.0, mass_scale=4.0):
    """Drive n pieces and keep, before every decision, the image without noise, the state and the teacher's action. net: the policy
    that drives; None: the rules of the first recording. The camera noise is added anew in training."""
    rng, B = np.random.default_rng(seed), env.B
    pieces, d = E.sample_pieces(rng, n), X.draw(rng, n)
    if net:
        d = D.spare(d, False)
    vary, out = np.random.default_rng(seed + 1), []
    for i in range(n // B):
        part, dice = np.arange(i * B, (i + 1) * B), np.random.default_rng(1000 * seed + i)
        mine = E.take(pieces, part)
        driver = D.DepthPolicy(net, env, seed + i) if net else VariedRule(vary, B) if i % 2 == 0 else X.Rule()
        states, L = States(model, mass_scale, mine), []
        teacher = I.Teacher(states, par)
        o = env.reset(mine, X.take(d, part))
        driver.start(B)
        for k in range(X.STEPS):
            length = env.z[:, 1] - env.z[:, 0]
            states.add(env.turned.copy(), env.commanded.copy(), env.lift.copy(), length)
            H = camera.render(wp.to_torch(env.sim.x).view(B, env.n, 3), env.h, S.LENGTH + 0.01, torch.Generator(env.device).manual_seed(0), 0.0, 0.0)
            z = torch.as_tensor(env.z, device=H.device, dtype=torch.float32)
            q, w = D.crop(H, z[:, 0] + S.JAW / 2, z[:, 1] - S.JAW / 2)
            label = teacher.act(dict(act=env.action, lift=env.lift))
            history = [np.stack([s[v] for s in states.path], 1) for v in ("cmd", "length", "lift")]
            L.append(dict(q=q.half().cpu(), w=w.cpu(), v=torch.as_tensor(D.values(*history)), a=label, turns=env.turned / 3))
            a = driver.act(o)
            o = env.step(np.where(dice.uniform(size=B)[:, None] < share, label, a) if share else a)
        back = states.springback()[..., 0].mean(0) / 0.3
        A = ((np.stack([s["a"] for s in L], 1) - P.A_MID) / P.A_HALF).astype(np.float32)
        aux = np.stack([np.stack([s["turns"] for s in L], 1), np.tile(back[:, None], (1, X.STEPS))], 2).astype(np.float32)
        out.append({k: torch.stack([s[k] for s in L], 1) for k in ("q", "w", "v")} | dict(A=torch.as_tensor(A), aux=torch.as_tensor(aux)))
        print(f"   recording {seed}: {(i + 1) * B}/{n} pieces, {sum(r['success'] for r in env.finish())}/{B} of the last batch succeed", flush=True)
    return join(out)


def join(D_):
    return {k: torch.cat([d[k] for d in D_]) for k in D_[0]}


# ---------------------------------------------------------------- training
def noisy(q, gen):
    """The noise of camera.render on clean images."""
    q = q + 0.0003 * torch.randn(q.shape, device=q.device, generator=gen)
    return torch.where(torch.rand(q.shape, device=q.device, generator=gen) < 0.02, torch.nan, q)


def fit(net, data, steps, lr, seed, device, batch=24):
    """Diffusion loss on the teacher's next actions plus the second output (turns and springback). Camera noise and lost images are
    drawn anew for every batch. Returns the running average of the weights."""
    torch.manual_seed(seed)
    pick, gen = torch.Generator().manual_seed(seed), torch.Generator(device).manual_seed(seed)
    net = net.to(device).train()
    average, (a, mask) = copy.deepcopy(net), I.chunks(data["A"].numpy())
    lost = torch.as_tensor(X.draw(np.random.default_rng(seed + 1), 8192)["lost"][:, :X.STEPS])
    rows = list(net.encoder.rows.parameters())
    rest = [p for p in net.parameters() if not any(p is q for q in rows)]
    opt = torch.optim.AdamW([dict(params=rest), dict(params=rows)], lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr / 5], steps, pct_start=0.1)          # the convolutions are trained already: 1/5 of the rate
    for s in range(steps):
        j = torch.randint(len(a), (batch,), generator=pick)
        seen = (~lost[torch.randint(len(lost), (batch,), generator=pick)]).float()
        w = data["w"][j].to(device)
        x = D.channels(noisy(data["q"][j].to(device).flatten(0, 1).float(), gen), w.flatten(0, 1)).unflatten(0, (batch, X.STEPS))
        z, _, u = net.encoder(x, w, torch.cat([data["v"][j], seen[..., None]], 2).to(device))
        e = nn.functional.smooth_l1_loss(u, data["aux"][j].to(device), beta=0.03, reduction="none").mean((0, 1))
        loss = net.loss(z, a[j].to(device), mask[j].to(device), draws=4)
        opt.zero_grad()
        (loss + 3 * e[0] + 0.3 * e[1]).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        keep = min(0.998, (1 + s) / (10 + s))
        with torch.no_grad():
            for p, r in zip(average.parameters(), net.parameters()):
                p.lerp_(r, 1 - keep)
        if (s + 1) % max(steps // 4, 1) == 0:
            print(f"   step {s + 1}/{steps}: action loss {loss.item():.3f}", flush=True)
    return average.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, nargs=3, default=(384, 512, 512), help="pieces per recording")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--dx", type=float, default=0.003, help="grid spacing [m]")
    ap.add_argument("--mass-scale", type=float, default=4.0, help="4 for speed; the exam ran with 1")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=X.HERE / "runs")
    a = ap.parse_args()
    if any(n % a.batch for n in a.rounds):
        ap.error("--rounds must be multiples of --batch")
    a.out.mkdir(parents=True, exist_ok=True)
    model, par = F.load(), json.loads((X.HERE / "weights" / "stronger_rule.json").read_text())
    torch.manual_seed(a.seed)
    net, data, env, start = D.network(), [], None, time.time()
    for k, (seed, n) in enumerate(zip(SEEDS, a.rounds)):
        f = a.out / f"depth_recording{k}.pt"
        if not f.exists():
            if env is None:
                wp.config.quiet, E.STEPS = True, X.STEPS
                env = DisturbedEnv(a.batch, dx=a.dx, mass_scale=a.mass_scale, cfl=0.3, device=a.device)
            torch.save(record(env, model, par, seed, n, net if k else None, TEACHER_SHARE[k], a.mass_scale), f)
        data.append(torch.load(f, weights_only=True))
        net = fit(net, join(data), a.steps, 1e-3 if k < 2 else 6e-4, 1000 * a.seed + k, a.device)
        print(f"round {k}: {sum(len(d['A']) for d in data)} episodes, {(time.time() - start) / 60:.0f} min", flush=True)
    torch.save(net.state_dict(), a.out / f"depth_seed{a.seed}.pt")


if __name__ == "__main__":
    main()
