"""Random disturbances for the twisting task and the hand-written rules that face them. The same code acts on the MPM
simulator (exam.py) and on the fast model (fast_model.py). Simulation only; the ranges are assumptions, not measurements.

    grip      share of the gripper turn that arrives 0.65-1.0 instead of 0.75-1.0; 60 % of the pieces slip once, for 1-3
              decisions in which only 20-60 % arrives
    delay     20-160 ms instead of 20-80 ms
    drives    the closing drive runs at 0.75-1.25 of the command (the encoder shows the true position)
    camera    10-30 % of the images lost; half of the pieces have 2-5 decisions in a row without an image; reading noise
              0.01-0.08 turns; 0-15 % of the readings off by half a turn; the other features off by a fixed 0-10 %

Controllers get the turns counted in one image (`turns`, nan without an image), never the simulator's own bookkeeping."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import controllers  # noqa: E402

STEPS, DT = 18, 0.2                              # decisions per piece; six more than in the main test, because slips and lost images cost time
SEEN = ("turns", "width", "top", "low", "side", "length", "cmd", "lift", "step")
SCALE = np.array([3.0, 0.03, 0.01, 0.01, 0.01, 0.15, 3.0, 0.02, 1.0, 2.0, 0.5, 0.03], np.float32)
N_OBS = len(SCALE) + 1


# ---------------------------------------------------------------- disturbances
def draw(rng, n, T=STEPS):
    """Disturbances of n pieces: dict of arrays, pieces first."""
    u = rng.uniform
    d = dict(base=u(0.65, 1.0, n), feed_gain=u(0.75, 1.25, n), delay=rng.integers(1, 9, n), noise=u(0.01, 0.08, n),
             p_half=u(0.0, 0.15, n), gain=u(0.9, 1.1, (n, 4)), p_lost=u(0.1, 0.3, n))
    k = np.arange(T)[None]
    start = rng.integers(2, 10, n)[:, None]
    slip = (start <= k) & (k < start + rng.integers(1, 4, n)[:, None]) & (u(size=n) < 0.6)[:, None]
    grip = np.clip(d["base"][:, None] * (1 + 0.05 * rng.standard_normal((n, T))), 0, 1)
    d["grip"] = grip * np.where(slip, u(0.2, 0.6, n)[:, None], 1.0)
    k = np.arange(T + 1)[None]
    start = rng.integers(3, 14, n)[:, None]
    dark = (start <= k) & (k < start + rng.integers(2, 6, n)[:, None]) & (u(size=n) < 0.5)[:, None]
    d["lost"] = dark | (u(size=(n, T + 1)) < d["p_lost"][:, None])
    d["lost"][:, 0] = False
    d["err"] = d["noise"][:, None] * rng.standard_normal((n, T + 1))
    d["half"] = np.where(u(size=(n, T + 1)) < d["p_half"][:, None], 0.5 * rng.choice([-1, 1], (n, T + 1)), 0.0)
    return d


def take(d, index):
    return {k: v[index] for k, v in d.items()}


def observe(d, k, o, counted):
    """Observation at decision k: simulator values o and the turns `counted` in the image, both disturbed."""
    lost = d["lost"][:, k]
    turns = counted + d["err"][:, k] + np.where(counted > 1.0, d["half"][:, k], 0.0)
    q = dict(o, turns=np.where(lost, np.nan, turns), step=np.full_like(o["cmd"], k / STEPS))
    for i, name in enumerate(("width", "top", "low", "side")):
        q[name] = np.where(lost, np.nan, o[name] * d["gain"][:, i])
    return q


def drive(d, action):
    """The action that reaches the grippers."""
    return action * np.stack([np.ones(len(action)), d["feed_gain"], np.ones(len(action))], 1)


def vector(o):
    """Observation -> (n, 13) network input: scaled values, 0 where missing, and a flag that there is an image."""
    v = np.concatenate([np.stack([o[k] for k in SEEN], 1), o["act"]], 1).astype(np.float32) / SCALE
    return np.concatenate([np.nan_to_num(v), np.isfinite(o["turns"])[:, None].astype(np.float32)], 1)


# ---------------------------------------------------------------- turn estimates for the tuned rules
GRID = np.arange(-0.2, 5.0, 0.02)


def shift(p, d, sd):
    """Move the densities p (n, e, grid) by d (n, e) turns and blur them by sd (n, e), in the Fourier domain."""
    f = np.fft.rfftfreq(p.shape[-1], GRID[1] - GRID[0])
    move = np.exp(-2j * np.pi * f * d[..., None] - 2 * (np.pi * f * sd[..., None]) ** 2)
    return np.maximum(np.fft.irfft(np.fft.rfft(p) * move, p.shape[-1]), 0)


def miscount_features(t, closed, lift, rate, width):
    """Inputs of the logistic model of the counting errors. t may have one axis more than the others."""
    closed, lift, rate, width = (np.broadcast_to(np.reshape(q, np.shape(q) + (1,) * (np.ndim(t) - np.ndim(q))), np.shape(t))
                                 for q in (closed, lift, rate, width))
    t = t - 2.5
    c, w = closed / 0.02 - 2, width / 0.004 - 7
    return np.stack([np.ones_like(t), t, t * t, c, t * c, lift / 0.01, rate, w, t * w, c * w], -1)


class PlainFilter:
    """Histogram filter over (turns in the dough, grip share). It knows slips, reading noise and rare half turns, but not that the
    camera miscounts more often when the twist is tight."""
    SHARE = np.arange(0.60, 1.041, 0.04)

    def __init__(self, n):
        self.p = np.zeros((n, len(self.SHARE), len(GRID)))
        self.p[:, :, np.argmin(np.abs(GRID))] = 1.0 / len(self.SHARE)
        self.cmd = np.zeros(n)

    def update(self, o):
        """Returns the mean of the turns in the dough."""
        d = self.SHARE[None] * (o["cmd"] - self.cmd)[:, None]
        self.cmd = o["cmd"].copy()
        q = 0.88 * shift(self.p, d, 0.05 * d + 0.004) + 0.12 * shift(self.p, 0.4 * d, 0.13 * d + 0.004)
        z = o["turns"][:, None] - GRID
        g = lambda m: 0.6 / 0.035 * np.exp(-0.5 * ((z - m) / 0.035) ** 2) + 0.4 / 0.08 * np.exp(-0.5 * ((z - m) / 0.08) ** 2)
        likelihood = 0.90 * g(0.0) + 0.06 * g(0.5) + 0.04 * g(-0.5) + 1e-3
        ok = np.isfinite(o["turns"])
        q[ok] *= likelihood[ok][:, None]
        self.p = q / np.maximum(q.sum((1, 2), keepdims=True), 1e-300)
        return self.p.sum(1) @ GRID


class CountFilter:
    """Histogram filter over (turns in the dough, grip share, counting error of the camera: -1/2, 0, +1/2 or +1 turn).
    The counting error is a Markov chain; its transition probabilities depend on turns, closing, lift, rate and width and
    were fitted to recorded images (weights/miscount.json, fast_model.py fit)."""
    SHARE = np.arange(0.64, 1.041, 0.08)
    ERROR = np.array([-0.5, 0.0, 0.5, 1.0])
    weights = None

    def __init__(self, n):
        if CountFilter.weights is None:
            CountFilter.weights = np.array(json.loads((HERE / "weights" / "miscount.json").read_text())["w"])   # (error before, feature, error now)
        self.p = np.zeros((n, 4, len(self.SHARE), len(GRID)))
        self.p[:, 1, :, np.argmin(np.abs(GRID))] = 1.0 / len(self.SHARE)
        self.cmd, self.span, self.width = np.zeros(n), None, None

    def update(self, o):
        """Returns the mean of the turns in the dough."""
        n = len(o["cmd"])
        if self.span is None:
            self.span, self.width = o["length"].copy(), np.where(np.isfinite(o["width"]), o["width"], 0.028)
        # 1. motion: the encoder turned by `new`; a slip is under way in about 12 % of the decisions
        new = (o["cmd"] - self.cmd)[:, None]
        self.cmd = o["cmd"].copy()
        d = np.tile(self.SHARE[None] * new, (1, 4))
        q = self.p.reshape(n, -1, len(GRID))
        q = 0.88 * shift(q, d, 0.05 * d + 0.004) + 0.12 * shift(q, 0.4 * d, 0.13 * d + 0.004)
        q = q.reshape(self.p.shape)
        # 2. the camera may start or stop to miscount
        x = miscount_features(np.tile(GRID, (n, 1)), self.span - o["length"], o["lift"], o["act"][:, 0], self.width)
        after = np.zeros_like(q)
        for a in range(4):
            u = x @ self.weights[a]
            u = np.exp(u - u.max(-1, keepdims=True))
            u /= u.sum(-1, keepdims=True)
            after += q[:, a][:, None] * np.moveaxis(u, -1, 1)[:, :, None]
        q = after
        # 3. the reading, if there is an image
        r = o["turns"]
        z = r[:, None, None] - GRID - self.ERROR[:, None]
        g = lambda m: 0.6 / 0.045 * np.exp(-0.5 * ((z - m) / 0.045) ** 2) + 0.4 / 0.085 * np.exp(-0.5 * ((z - m) / 0.085) ** 2)
        likelihood = 0.925 * g(0.0) + 0.0375 * (g(0.5) + g(-0.5)) + 1e-3
        ok = np.isfinite(r)
        q[ok] *= likelihood[ok][:, :, None]
        self.p = q / np.maximum(q.sum((1, 2, 3), keepdims=True), 1e-300)
        return self.p.sum((1, 2)) @ GRID


# ---------------------------------------------------------------- the two rules
PUBLISHED = dict(target=2.8, rate=1.97, feed=0.365, lift=0.003, slow=0.92, look=2.0, brake=1.6, back=1.0)      # feedback_predict of ../controllers.py


class Rule:
    """Feedback with springback prediction, as `feedback_predict` in ../controllers.py. turn_filter=None: last reading plus
    encoders, half turns resolved to the nearest value, as in the main study. Otherwise turns come from that filter."""

    def __init__(self, par=None, turn_filter=None):
        self.par, self.turn_filter = PUBLISHED | (par or {}), turn_filter

    def start(self, n):
        self.filter = self.turn_filter(n) if self.turn_filter else None
        self.t, self.cmd, self.share = np.zeros(n), np.zeros(n), np.full(n, 0.9)
        self.goal = np.full(n, np.nan)
        self.last = np.tile([0.028, 0.012, 0.005, 0.002], (n, 1))              # camera features, kept while there is no image

    def estimate(self, o):
        f = np.stack([o[k] for k in ("width", "top", "low", "side")], 1)
        self.last = np.where(np.isfinite(f), f, self.last)
        if self.filter:
            return self.filter.update(o)
        r = o["turns"]
        ok = np.isfinite(r)
        guess = self.t + self.share * (o["cmd"] - self.cmd)
        self.t = np.where(ok, r + 0.5 * np.round((guess - r) / 0.5), guess)
        self.cmd = o["cmd"].copy()
        m = ok & (o["cmd"] > 0.5)
        self.share[m] = np.clip(self.t[m] / o["cmd"][m], 0.6, 1.0)
        return self.t

    def act(self, o):
        p, t, w = self.par, self.estimate(o), controllers.springback_model()
        new = np.isnan(self.goal) & (t >= p["look"])
        if new.any():
            X = np.column_stack([t, self.last, o["length"], o["cmd"], o["lift"]])
            back = np.clip(controllers.quadratic(X, w["mean"], w["std"]) @ w["weights"], 0.1, 0.8)
            self.goal[new] = (p["target"] + p["back"] * back)[new]
        left = np.where(np.isnan(self.goal), 3.0, self.goal) - t - 0.045 * o["act"][:, 0]
        full = np.where(t > 1.5, p["rate"] * p["slow"], p["rate"])
        r = np.where(left > (p["brake"] + 0.1) * full * DT, full, np.clip(left / (p["brake"] * DT), 0, full))
        return np.stack([r, np.full_like(r, p["feed"]), np.clip((p["lift"] - o["lift"]) / DT, -0.03, 0.03)], 1)


def stronger_rule():
    """The rule with CountFilter and settings tuned on the fast model (tune_rule.py)."""
    return Rule(json.loads((HERE / "weights" / "stronger_rule.json").read_text()), turn_filter=CountFilter)
