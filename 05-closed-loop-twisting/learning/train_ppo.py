"""PPO on the fast model. The actor sees only the disturbed history; the critic also sees the hidden parameters. Simulation only.

    python train_ppo.py --seed 1            300 iterations, 15-25 min on a CPU, writes runs/ppo_s1.pt
Three seeds were trained. 64 MPM pieces of another batch chose the one that went to the exam."""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn

import disturbances as X
import env as E
import fast_model as F
import policies as P

T = X.STEPS


def privileged(env, d):
    """What only the critic sees: hidden parameters, true turns, grip, disturbances of the piece."""
    h = (env.h - [0, 0, 1, 1, 0, 1, 1000, 0.2, 0.152]) / [0.4, 0.32, 0.2, 0.2, 0.06, 0.06, 290, 0.06, 0.009]
    return np.column_stack([h, env.st["true"] / 3, d["base"], d["grip"][:, min(env.k, T - 1)], d["feed_gain"], d["delay"] / 8, d["noise"] * 10]).astype(np.float32)


def collect(env, actor, rng, n):
    """One batch of episodes: actor inputs, critic inputs, actions, log-probabilities (T, n, ...) and the targets of the estimator."""
    env.mass_scale = float(rng.choice([1.0, 4.0], p=[0.8, 0.2]))
    pieces, d = E.sample_pieces(rng, n), X.draw(rng, n)
    o, history, std = env.reset(pieces, d), P.History(n), actor.log_std.exp().detach()
    xs, cs, us, ls = [], [], [], []
    for _ in range(T):
        x = torch.as_tensor(history.add(o))
        cs.append(torch.cat([x, torch.as_tensor(privileged(env, d))], 1))
        with torch.no_grad():
            m = actor(x)
            u = m + std * torch.randn_like(m)
        xs.append(x)
        us.append(u)
        ls.append((-0.5 * ((u - m) / std) ** 2 - actor.log_std.detach()).sum(1))
        o = env.step(P.command(u.numpy(), o))
    result = env.result()
    turns = np.stack([s["true"] for s in env.path[:T]]) / 3
    back = np.tile((env.st["true"] - result[2]) / 0.3, (T, 1))
    return *(torch.stack(v) for v in (xs, cs, us, ls)), torch.as_tensor(np.stack([turns, back], 2).astype(np.float32)), result


def advantages(value, final):
    """Generalised advantage estimate (lambda 0.97) without discount; the reward comes only at the end."""
    adv = torch.zeros_like(value)
    last = adv[-1] = final - value[-1]
    for k in range(T - 2, -1, -1):
        last = adv[k] = value[k + 1] - value[k] + 0.97 * last
    return adv


def train(model, seed, iters, n=4096):
    torch.manual_seed(seed)
    rng, env, actor = np.random.default_rng(10_000 + seed), F.FastTwist(model, 1.0, 20_000 + seed), P.Actor()
    critic = P.mlp((T * X.N_OBS + T + 15, 256, 256, 1), nn.ELU)
    policy = [*actor.action.parameters(), actor.log_std]
    opt = torch.optim.Adam([dict(params=policy, lr=3e-4), dict(params=critic.parameters(), lr=1e-3)])
    opt_estimator = torch.optim.Adam(actor.estimator.parameters(), lr=1e-3)
    best, start = (-1.0, None), time.time()
    for it in range(iters):
        x, c, u, logp, target, result = collect(env, actor, rng, n)
        with torch.no_grad():
            value = critic(c)[..., 0]
            adv = advantages(value, torch.as_tensor(F.reward(result)))
            ret, adv = (adv + value).flatten(), ((adv - adv.mean()) / (adv.std() + 1e-6)).flatten()
        x, c, u, logp, target, kl = x.flatten(0, 1), c.flatten(0, 1), u.flatten(0, 1), logp.flatten(), target.flatten(0, 1), 0.0
        inputs = actor.inputs(x)                 # the estimates stay fixed during the update; otherwise their change would count as a change of the policy
        for _ in range(4):
            for j in torch.randperm(len(x)).split(8192):
                m, std = torch.tanh(actor.action(inputs[j])), actor.log_std.exp()
                log_ratio = (-0.5 * ((u[j] - m) / std) ** 2 - actor.log_std).sum(1) - logp[j]
                ratio = log_ratio.exp()
                gain = torch.min(ratio * adv[j], ratio.clamp(0.8, 1.2) * adv[j]).mean()
                loss = -gain + 0.5 * ((critic(c[j])[:, 0] - ret[j]) ** 2).mean() - 0.0005 * actor.log_std.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy, 0.5)
                opt.step()
                kl = float((ratio - 1 - log_ratio).mean().detach())
                if kl > 0.05:
                    break
            if kl > 0.03:
                break
        for j in torch.randperm(len(x)).split(4096):
            opt_estimator.zero_grad()
            ((actor.estimator(x[j]) - target[j]) ** 2).mean().backward()
            opt_estimator.step()
        opt_estimator.param_groups[0]["lr"] = 1e-3 * max(1 - it / iters, 0.1)
        rate = opt.param_groups[0]["lr"] * (0.7 if kl > 0.02 else 1.4 if kl < 0.007 else 1.0)
        opt.param_groups[0]["lr"] = float(np.clip(rate, 3e-5, 5e-4)) * (1.0 if it < 0.7 * iters else 0.98)
        with torch.no_grad():
            actor.log_std.clamp_(-3.0, 0.0)
        if (it + 1) % 10 == 0 and it + 1 >= 0.5 * iters or it == iters - 1:
            # success moves up and down during training: keep the best of the second half, on one fixed set of pieces, without exploration noise
            score = float(F.reward(F.evaluate(model, P.PPOPolicy(actor), seed=77_777)).mean())
            actor.train()
            if score > best[0]:
                best = (score, copy.deepcopy(actor.state_dict()))
        if it % 20 == 0 or it == iters - 1:
            print(f"iteration {it}: success on the fast model {result[1].mean():.3f}, {time.time() - start:.0f} s", flush=True)
    actor.load_state_dict(best[1])
    return actor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=300)
    a = ap.parse_args()
    model = F.load()
    actor = train(model, a.seed, a.iters)
    out = X.HERE / "runs" / f"ppo_s{a.seed}.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save(actor.state_dict(), out)
    print(f"{out}: {F.evaluate(model, P.PPOPolicy(actor))[1].mean():.3f} success on new pieces of the fast model")


if __name__ == "__main__":
    main()
