"""A diffusion policy that maps depth images to gripper actions, and its rival: the tuned rule with a small counting network.
Simulation only.

The policy sees the noisy depth image between the grippers, the gripper readings and whether there was an image. It gets no count of
turns and none of the numbers of ../camera.py. It was not learned from scratch: its convolutions start from the counting network, and
in training a second output learned the true turns and the springback. That output does not drive the grippers.

In exam.py, reading noise, half-turn errors and gains act on numbers, so they cannot reach a policy that reads the image. The rival is
spared them too. Lost images, slips and the feed error stay for both, and both get 20 ms of extra delay for computing."""
import json

import numpy as np
import torch
import torch.nn as nn

import disturbances as X                         # first: it makes the modules of ../ importable
import camera
import policies as P
import strands as S

ROWS, COLS = 160, 60                             # image between the grippers, 1 mm pixels
N_VALUES = 8
COMPUTING = 1                                    # extra delay [ticks of 20 ms]


# ---------------------------------------------------------------- inputs
def crop(H, lo, hi):
    """Height images H (n, nz, ny) [m] and the free part lo..hi (n,) [m] -> rows from lo on (n, ROWS, ny), nan outside; row weights (n, ROWS)."""
    z = lo[:, None] + (torch.arange(ROWS, device=H.device) + 0.5) * camera.PIXEL
    w = ((hi[:, None] - z) / camera.PIXEL + 0.5).clamp(0, 1)
    q = torch.gather(H, 1, (z / camera.PIXEL).long().clamp(0, H.shape[1] - 1)[..., None].expand(-1, -1, H.shape[2]))
    return torch.where((w > 0)[..., None], q, torch.nan), w


def channels(q, w):
    """Cropped heights q, weights w -> (n, 4, ROWS, ny): height about the mean, valid pixel, row between the grippers, position across."""
    n, _, ny = q.shape
    ok = torch.isfinite(q)
    q = torch.where(ok, q, 0.0)
    mean = q.sum((1, 2), keepdim=True) / ok.sum((1, 2), keepdim=True).clamp(min=1)
    across = torch.linspace(-1, 1, ny, device=q.device).expand(n, ROWS, ny)
    return torch.stack([torch.where(ok, (q - mean) / 0.005, 0.0), ok.float(), w[..., None].expand(n, ROWS, ny), across], 1)


def view(env):
    """Last noisy image of an environment, cropped to the part between the grippers."""
    z = torch.as_tensor(env.z, device=env.image.device, dtype=torch.float32)
    return crop(env.image, z[:, 0] + S.JAW / 2, z[:, 1] - S.JAW / 2)


def values(cmd, length, lift):
    """Gripper readings up to now (n, k + 1) -> (n, 7): turns commanded, distance, lift, their last changes, and the decision number."""
    change = lambda v: v[:, -1] - v[:, -2] if v.shape[1] > 1 else np.zeros(len(v))
    k = cmd.shape[1] - 1
    return np.stack([cmd[:, -1] / 3, (length[:, -1] - 0.14) / 0.02, lift[:, -1] / 0.01, change(cmd) / 0.4, change(length) / 0.005,
                     change(lift) / 0.005, np.full(len(cmd), k / X.STEPS)], 1).astype(np.float32)


# ---------------------------------------------------------------- networks
class RowNet(nn.Module):
    """2D convolutions that keep the rows, then dilated 1D convolutions along the strands: (n, 4, ROWS, COLS) -> (n, d, ROWS)."""

    def __init__(self, ch=32, d=96):
        super().__init__()
        block = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 5, (1, 2), 2), nn.GroupNorm(8, o), nn.GELU())
        self.image = nn.Sequential(block(4, ch), block(ch, ch), block(ch, 2 * ch), block(2 * ch, 2 * ch))
        self.mix = nn.Conv1d(8 * ch, d, 1)
        self.along = nn.ModuleList(nn.Sequential(nn.Conv1d(d, d, 5, padding=2 * k, dilation=k), nn.GroupNorm(8, d), nn.GELU(), nn.Conv1d(d, d, 1))
                                   for k in (1, 2, 4, 8, 16))

    def forward(self, x):
        h = self.mix(self.image(x).permute(0, 1, 3, 2).flatten(1, 2))
        for m in self.along:
            h = h + m(h)
        return h


class CountingNetwork(nn.Module):
    """Twist rate of every row; their sum is the number of turns in the image."""

    def __init__(self, d=96):
        super().__init__()
        self.rows, self.out = RowNet(d=d), nn.Conv1d(d, 1, 1)

    def forward(self, x, w):
        return (self.out(self.rows(x))[:, 0] * 10.0 * w).sum(1) * camera.PIXEL


class Encoder(nn.Module):
    """RowNet, two summaries of the rows and a GRU over the decisions so far. `aux`: turns / 3 and springback / 0.3, for training only."""

    def __init__(self, w=128, d=96):
        super().__init__()
        self.rows = RowNet(d=d)
        self.places = nn.Sequential(nn.Conv1d(d, 32, 5, 4, 2), nn.GELU(), nn.Conv1d(32, 32, 5, 4, 2), nn.GELU(), nn.Flatten(), nn.Linear(320, 64))
        self.total = nn.Linear(d, 64)
        self.gru = nn.GRU(128 + N_VALUES, w, batch_first=True)
        self.aux = nn.Sequential(nn.Linear(w + 128, w), nn.SiLU(), nn.Linear(w, 2))

    def forward(self, x, w, v, h=None):
        """Images x (n, k, 4, ROWS, COLS), row weights w (n, k, ROWS), values v (n, k, N_VALUES); the last value says whether there is an image."""
        n, k = x.shape[:2]
        r, w = self.rows(x.flatten(0, 1)), w.flatten(0, 1)
        f = torch.cat([self.total((r * w[:, None]).sum(2) / 50), self.places(r)], 1).view(n, k, -1) * v[..., -1:]
        z, h = self.gru(torch.cat([f, v], 2), h)
        return z, h, self.aux(torch.cat([z, f], 2))


def counting_network():
    net = CountingNetwork()
    net.load_state_dict(torch.load(X.HERE / "weights" / "counting_network.pt", weights_only=True, map_location="cpu"))
    return net.eval()


def network():
    """The diffusion policy of policies.py with the image encoder, before training: the convolutions come from the counting network."""
    net = P.Diffusion()
    net.encoder = Encoder()
    net.encoder.rows.load_state_dict(counting_network().rows.state_dict())
    return net


# ---------------------------------------------------------------- controllers
class DepthPolicy:
    """start(n) and act(observation) as the other controllers; the image comes from `env`, the simulator that it drives."""

    def __init__(self, net, env, seed=0):
        self.net, self.env, self.seed, self.device = net.eval(), env, seed, next(net.parameters()).device

    def start(self, n):
        self.h, self.gen, self.past = None, torch.Generator(self.device).manual_seed(self.seed), []

    def act(self, o):
        self.past.append((o["cmd"].copy(), o["length"].copy(), o["lift"].copy()))
        seen = np.isfinite(o["turns"]).astype(np.float32)                                    # of the reading only whether there is one
        v = np.concatenate([values(*(np.stack(q, 1) for q in zip(*self.past))), seen[:, None]], 1)
        with torch.no_grad():
            q, w = view(self.env)
            z, self.h, _ = self.net.encoder(channels(q, w)[:, None], w[:, None], torch.as_tensor(v, device=self.device)[:, None], self.h)
            a = self.net.sample(z[:, 0], self.gen)[:, 0]
        return a.cpu().numpy().astype(float) * P.A_HALF + P.A_MID


class CountingRule(X.Rule):
    """The hand-written rule with PlainFilter, settings tuned for the errors of the counting network. The turns come from the network."""

    def __init__(self, env):
        super().__init__(json.loads((X.HERE / "weights" / "counting_rule.json").read_text()), X.PlainFilter)
        self.env, self.net = env, counting_network().to(env.device)

    def act(self, o):
        with torch.no_grad():
            q, w = view(self.env)
            turns = self.net(channels(q, w), w).cpu().numpy().astype(float)
        return super().act(dict(o, turns=np.where(np.isfinite(o["turns"]), turns, np.nan)))


NAMES = ("depth_seed0", "depth_seed1", "depth_seed2", "counting_rule")


def make(name, env):
    if name == "counting_rule":
        return CountingRule(env)
    net = P.Diffusion()
    net.encoder = Encoder()
    net.load_state_dict(torch.load(X.HERE / "weights" / f"{name}.pt", weights_only=True, map_location="cpu"))
    return DepthPolicy(net.to(env.device), env)


def spare(d, readings):
    """Disturbances for this exam: extra delay; with `readings` also none of the errors that act on numbers."""
    d = dict(d, delay=d["delay"] + COMPUTING)
    return dict(d, err=0 * d["err"], half=0 * d["half"], gain=0 * d["gain"] + 1.0) if readings else d
