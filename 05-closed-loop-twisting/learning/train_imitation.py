"""Behaviour cloning and a diffusion policy, both taught by the same teacher on the fast model. Simulation only.

The teacher is the stronger rule, but it knows the true turns and the springback that the fast model expects. No real robot has
such a teacher. The students see only the disturbed history. Round 0 copies 3000 teacher episodes; in six more rounds (DAgger) the
student drives and the teacher labels what it should have done.

    python train_imitation.py --kind cloning --seed 1            about 10 min on a CPU, writes runs/cloning_s1.pt
Three seeds each were trained; the best one on the fast model went to the exam."""
import argparse
import copy
import json
import time

import numpy as np
import torch
import torch.nn as nn

import disturbances as X
import env as E
import fast_model as F
import policies as P
import strands as S

NOISE = np.array([0.25, 0.08, 0.003])            # added to the teacher's action while it drives; the label is the plain action


class Teacher:
    def __init__(self, env, par):
        self.env, self.par = env, par

    def act(self, o):
        env, p, t = self.env, self.par, self.env.st["true"]
        back = env.springback()[..., 0].mean(0) if env.k > 1 else np.zeros(env.n)
        goal = np.where(t > 1.0, S.TARGET + np.clip(back, 0, 0.9), 3.2)
        left = goal - t - 0.045 * o["act"][:, 0]
        full = np.where(t > 1.5, p["rate"] * p["slow"], p["rate"])
        r = np.where(left > (p["brake"] + 0.1) * full * X.DT, full, np.clip(left / (p["brake"] * X.DT), 0, full))
        return np.stack([r, np.full_like(r, p["feed"]), np.clip((p["lift"] - o["lift"]) / X.DT, -0.03, 0.03)], 1)


def record(model, par, seed, n, student=None, share=0.0):
    """Episodes labelled by the teacher. The teacher drives, with noise, or the student does and the teacher takes over single
    decisions with probability `share`."""
    rng = np.random.default_rng(seed)
    pieces, d = E.sample_pieces(rng, n), X.draw(rng, n)
    env = F.FastTwist(model, float(rng.choice([1.0, 4.0], p=[0.8, 0.2])), seed)
    o, teacher, V, A, turns = env.reset(pieces, d), Teacher(env, par), [], [], []
    if student:
        student.start(n)
    for _ in range(X.STEPS):
        a = teacher.act(o)
        V.append(X.vector(o))
        A.append(a)
        turns.append(env.st["true"] / 3)
        b = a + rng.standard_normal(a.shape) * NOISE * (a[:, :1] > 0.3)
        if student:
            b = np.where(rng.uniform(size=n)[:, None] < share, b, student.act(o))
        o = env.step(b)
    back = (env.st["true"] - env.result()[2]) / 0.3
    aux = np.stack([np.stack(turns, 1), np.tile(back[:, None], (1, X.STEPS))], 2)
    return dict(V=np.stack(V, 1), A=((np.stack(A, 1) - P.A_MID) / P.A_HALF).astype(np.float32), aux=aux.astype(np.float32))


def chunks(A):
    """(n, T, 3) -> the next actions at every decision (n, T, CHUNK, 3), and a mask for the end of the episode."""
    n, T = A.shape[:2]
    a, mask = np.zeros((n, T, P.CHUNK, 3), np.float32), np.zeros((n, T, P.CHUNK, 1), np.float32)
    for h in range(P.CHUNK):
        a[:, :T - h, h], mask[:, :T - h, h] = A[:, h:], 1
    return torch.as_tensor(a), torch.as_tensor(mask)


def fit(net, D, steps, lr, seed):
    """Train on the episodes D; returns the running average of the weights."""
    torch.manual_seed(seed)
    average, opt = copy.deepcopy(net), torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.1)
    V, aux, (a, mask) = torch.as_tensor(D["V"]), torch.as_tensor(D["aux"]), chunks(D["A"])
    net.train()
    for s in range(steps):
        j = torch.randint(0, len(V), (128,))
        z, _ = net.encoder(V[j])
        loss = net.loss(z, a[j], mask[j]) + 0.3 * ((net.encoder.aux(z) - aux[j]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        keep = min(0.998, (1 + s) / (10 + s))
        with torch.no_grad():
            for q, r in zip(average.parameters(), net.parameters()):
                q.lerp_(r, 1 - keep)
    return average.eval()


def train(kind, model, par, seed=0, rounds=6, n=3000, steps=2500):
    start, D = time.time(), record(model, par, 300_000 + 100 * seed, n)
    torch.manual_seed(seed)
    net = P.NETS[kind]()
    for k in range(rounds + 1):
        net = fit(net, D, steps, 1e-3 if k < rounds else 6e-4, 1000 * seed + k)
        ok = F.evaluate(model, P.Student(net), seed=77_777)[1].mean()
        print(f"{kind} round {k}: {len(D['V'])} episodes, success on the fast model {ok:.3f}, {time.time() - start:.0f} s", flush=True)
        if k < rounds:
            new = record(model, par, 300_001 + 100 * seed + k, n, P.Student(net, k), 0.3 if k == 0 else 0.0)
            D = {q: np.concatenate([D[q], new[q]]) for q in D}
    return net


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=P.NETS, default="cloning")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--n", type=int, default=3000, help="episodes per round")
    ap.add_argument("--steps", type=int, default=2500, help="gradient steps per round")
    a = ap.parse_args()
    model, par = F.load(), json.loads((X.HERE / "weights" / "stronger_rule.json").read_text())
    net = train(a.kind, model, par, a.seed, a.rounds, a.n, a.steps)
    out = X.HERE / "runs" / f"{a.kind}_s{a.seed}.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save(net.state_dict(), out)
    print(f"{out}: {F.evaluate(model, P.Student(net))[1].mean():.3f} success on new pieces of the fast model")


if __name__ == "__main__":
    main()
