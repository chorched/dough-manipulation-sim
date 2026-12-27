"""The learned policies: PPO actor, behaviour cloning, diffusion policy. All see the same disturbed history: camera features,
encoders and their own actions. Every class at the end has start(n) and act(observation), like disturbances.Rule."""
import math

import numpy as np
import torch
import torch.nn as nn

import disturbances as X

T, TARGET = X.STEPS, 2.8


def mlp(sizes, act):
    layers = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(i, o), act()]
    return nn.Sequential(*layers[:-1])


# ---------------------------------------------------------------- PPO
MID = HALF = np.array([1.25, 0.35, 0.006])       # turn rate 0-2.5 turns/s, feed 0-0.7, lift height 0-12 mm: what the recorded episodes cover
START = (0.5, 0.0, -0.4)


class Actor(nn.Module):
    """Whole history (n, T * N_OBS + T), zeros for the future -> mean action in [-1, 1]. `estimator` gives (turns / 3,
    springback / 0.3); it is trained by regression only and its two numbers are extra inputs of `action`."""

    def __init__(self, w=256):
        super().__init__()
        n = T * X.N_OBS + T
        self.estimator, self.action = mlp((n, w, w, 128, 2), nn.ELU), mlp((n + 3, w, w, 128, 3), nn.ELU)
        self.log_std = nn.Parameter(torch.full((3,), -0.7))
        with torch.no_grad():
            self.action[-1].weight.mul_(0.01)
            self.action[-1].bias.copy_(torch.atanh(torch.tensor(START)))

    def inputs(self, x):
        """History, both estimates and the turns still to go. No gradient into the estimator."""
        with torch.no_grad():
            b = self.estimator(x)
            return torch.cat([x, b, (TARGET + 0.3 * b[:, 1:] - 3 * b[:, :1]).clamp(-1, 3)], 1)

    def forward(self, x):
        return torch.tanh(self.action(self.inputs(x)))


class History:
    """Builds the actor's input from single observations."""

    def __init__(self, n):
        self.h, self.k = np.zeros((n, T, X.N_OBS), np.float32), 0

    def add(self, o):
        n = len(self.h)
        self.h[:, self.k] = X.vector(o)
        step = np.zeros((n, T), np.float32)
        step[:, self.k] = 1
        self.k += 1
        return np.concatenate([self.h.reshape(n, -1), step], 1)


def command(u, o):
    """Actor output -> (turn rate, feed, lift speed)."""
    a = MID + HALF * np.clip(u, -1, 1)
    return np.stack([a[:, 0], a[:, 1], np.clip((a[:, 2] - o["lift"]) / X.DT, -0.03, 0.03)], 1)


class PPOPolicy:
    def __init__(self, actor):
        self.net = actor.eval()

    def start(self, n):
        self.history = History(n)

    def act(self, o):
        with torch.no_grad():
            return command(self.net(torch.as_tensor(self.history.add(o))).numpy(), o)


# ---------------------------------------------------------------- imitation
CHUNK, LEVELS = 4, 50                            # actions predicted at once (only the first is executed), noise levels
A_MID, A_HALF = np.array([1.25, 0.35, 0.0]), np.array([1.25, 0.35, 0.03])


class Encoder(nn.Module):
    """Causal: a GRU over the observations so far. `aux` predicts turns / 3 and springback / 0.3 during training."""

    def __init__(self, w=128):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(X.N_OBS, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.gru, self.aux = nn.GRU(w, w, batch_first=True), nn.Linear(w, 2)

    def forward(self, v, h=None):
        return self.gru(self.inp(v), h)


class Cloning(nn.Module):
    """Behaviour cloning: regresses the next actions."""

    def __init__(self, w=128):
        super().__init__()
        self.encoder, self.head = Encoder(w), mlp((w, 256, 256, CHUNK * 3), nn.SiLU)

    def loss(self, z, a, mask):
        e = (self.head(z).view(*z.shape[:2], CHUNK, 3) - a) ** 2
        return (e * mask).sum() / (3 * mask.sum())

    def sample(self, z, gen=None):
        return self.head(z).view(-1, CHUNK, 3)


class Diffusion(nn.Module):
    """Diffusion policy: denoises the next actions, given the encoder state. 50 noise levels, 10 DDIM steps to sample."""

    def __init__(self, w=128):
        super().__init__()
        self.encoder, self.inp = Encoder(w), nn.Linear(CHUNK * 3 + 32 + w, 256)
        self.blocks = nn.ModuleList([nn.Sequential(nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256)) for _ in range(3)])
        self.out = nn.Linear(256, CHUNK * 3)
        f = torch.cos((torch.arange(LEVELS + 1) / LEVELS + 0.008) / 1.008 * math.pi / 2) ** 2
        self.register_buffer("signal", (f / f[0]).clamp(1e-4, 1.0))

    def noise(self, a, t, z):
        q = t.float()[..., None] * torch.exp(-math.log(1000.0) * torch.arange(16, device=a.device) / 16)
        h = self.inp(torch.cat([a, torch.sin(q), torch.cos(q), z], -1))
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)

    def loss(self, z, a, mask, draws=1):
        """Mean over `draws` noise levels per decision."""
        z, a, mask = (q[None].expand(draws, *q.shape) for q in (z, a.flatten(2), mask.expand(*a.shape).flatten(2)))
        t = torch.randint(1, LEVELS + 1, a.shape[:-1], device=a.device)
        s, e = self.signal[t][..., None], torch.randn_like(a)
        return ((self.noise(s.sqrt() * a + (1 - s).sqrt() * e, t, z) - e) ** 2 * mask).sum() / mask.sum()

    def sample(self, z, gen=None, steps=10):
        a = torch.randn((len(z), CHUNK * 3), device=z.device, generator=gen)
        levels = torch.linspace(LEVELS, 0, steps + 1).round().long().tolist()
        for t, u in zip(levels[:-1], levels[1:]):
            s, r = self.signal[t], self.signal[u]
            e = self.noise(a, torch.full((len(z),), t, device=z.device), z)
            x = ((a - (1 - s).sqrt() * e) / s.sqrt()).clamp(-1.2, 1.2)
            e = (a - s.sqrt() * x) / (1 - s).sqrt()
            a = r.sqrt() * x + (1 - r).sqrt() * e
        return a.view(-1, CHUNK, 3)


NETS = dict(cloning=Cloning, diffusion=Diffusion)


class Student:
    def __init__(self, net, seed=0):
        self.net, self.seed = net.eval(), seed

    def start(self, n):
        self.h, self.gen = None, torch.Generator().manual_seed(self.seed)

    def act(self, o):
        with torch.no_grad():
            z, self.h = self.net.encoder(torch.as_tensor(X.vector(o))[:, None], self.h)
            a = self.net.sample(z[:, 0], self.gen)[:, 0]
        return a.numpy().astype(float) * A_HALF + A_MID


# ---------------------------------------------------------------- the five controllers of the exam
NAMES = ("published_rule", "ppo", "stronger_rule", "cloning", "diffusion")


def make(name):
    if name == "published_rule":
        return X.Rule()
    if name == "stronger_rule":
        return X.stronger_rule()
    net = Actor() if name == "ppo" else NETS[name]()
    net.load_state_dict(torch.load(X.HERE / "weights" / f"{name}.pt", weights_only=True))
    return PPOPolicy(net) if name == "ppo" else Student(net)
