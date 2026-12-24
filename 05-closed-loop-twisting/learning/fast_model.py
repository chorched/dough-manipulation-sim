"""A fast model of the twisting task, fitted to recorded MPM episodes, on which the policies are trained. Simulation only.

The MPM simulator gives about 2.5 decisions per second and piece, too few for learning. Two things are known exactly and are computed:
the motion of the grippers and the turns that get past the grip. Three things are learned, by five small networks each:
    outcome     springback after release, and whether the shape criteria hold
    camera      width and heights that the image shows
    miscount    whether the turn counter reads half a turn too few, right, half a turn or a whole turn too many
The reward uses the mean of the five outcome networks minus their spread, so a policy gains nothing where data are missing.

    python fast_model.py            checks on dough batches the networks did not see, then fits data/episodes.npz again (4 min, 4 CPU cores)
The published policies were trained with weights/fast_model.pt; a new fit is written to runs/ and is similar, not identical."""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn as nn

import disturbances as X
import env as E
import strands as S

HIDDEN = ("s_G", "s_y", "s_h", "s_e", "d_md", "dia", "adh", "mu_table", "span")       # dough, bench, distance between grippers
MEMBERS, DT = 5, E.DT


# ---------------------------------------------------------------- known motion
def move(st, before, a, delay, share):
    """One decision of env.TwistEnv.step without the dough. st: dict of cmd, true, lift, length (n,); before, a (n, 3): action
    in force until and after `delay` ticks; share (n,): part of the gripper turn that arrives. Returns the new state."""
    cmd, true, lift, length = (st[k].copy() for k in ("cmd", "true", "lift", "length"))
    tick, r = DT / E.TICKS, S.R_HELIX
    for i in range(E.TICKS):
        u = np.where((i >= delay)[:, None], a, before)
        theta, omega, free = 2 * math.pi * cmd, 2 * math.pi * u[:, 0], length - S.JAW
        strand = free + (r * theta) ** 2 / (2 * np.maximum(free, 0.02))
        end = np.sqrt(np.maximum(strand ** 2 - (r * theta) ** 2, 0.0))
        v = np.where(end > 1e-4, r ** 2 * theta * omega / np.maximum(end, 1e-4), 0.0)
        v = np.where(free > 0.05, np.clip(u[:, 1] * v, 0, 0.15), 0.0)
        z = lift + u[:, 2] * tick
        lift = np.where((z >= 0) & (z <= E.LIFT_MAX), z, lift)
        cmd, true, length = cmd + u[:, 0] * tick, true + u[:, 0] * share * tick, length - v * tick
    return dict(cmd=cmd, true=true, lift=lift, length=length)


def start_state(span):
    n = len(span)
    return dict(cmd=np.zeros(n), true=np.zeros(n), lift=np.zeros(n), length=np.asarray(span, float).copy())


def hidden(pieces):
    """(n, 9) hidden parameters, the first two as logarithms."""
    return np.stack([np.log(pieces[k]) if k in ("s_G", "s_y") else np.asarray(pieces[k], float) for k in HIDDEN], 1)


# ---------------------------------------------------------------- inputs of the networks
def path_inputs(h, path, mass_scale):
    """Whole episode -> inputs of the outcome networks. path: dict of (T + 1, n)."""
    true, cmd, lift, length = (path[k] for k in ("true", "cmd", "lift", "length"))
    T, n = true.shape[0] - 1, true.shape[1]
    turned, closed, middle = np.diff(true, axis=0), -np.diff(length, axis=0), 0.5 * (true[1:] + true[:-1])
    cols = [true[-1], cmd[-1], np.maximum(length[0] - length[-1], 0), lift[-1], lift.mean(0), np.log(mass_scale) * np.ones(n)]
    for a, b in ((-1, 1.0), (1.0, 2.0), (2.0, 9.0)):           # mean speed and closing per turn in three parts of the winding
        w = (middle > a) & (middle <= b) & (turned > 1e-3)
        t = (turned * w).sum(0)
        cols += [t / np.maximum(w.sum(0) * DT, DT), (closed * w).sum(0) / np.maximum(t, 0.1)]
    moving = turned > 0.01
    last = np.where(moving.any(0), T - np.argmax(moving[::-1], 0), 0)
    cols += [(T - last) * DT, np.abs(np.diff(turned, axis=0)).max(0) / DT]
    return np.column_stack([h] + cols)


def state_inputs(h, st, rate, span):
    return np.column_stack([h, st["true"], st["cmd"], st["lift"], st["length"], rate, span - st["length"]])


def miscount_inputs(h, st, rate, span, previous, mass_scale):
    """State, and what the image before did (-1, 0, 1, 2 half turns off)."""
    n = len(rate)
    return np.column_stack([state_inputs(h, st, rate, span), previous == -1, previous == 1, previous == 2, np.log(mass_scale) * np.ones(n)])


# ---------------------------------------------------------------- networks
def net(i, o, w=96):
    return nn.Sequential(nn.Linear(i, w), nn.SiLU(), nn.Dropout(0.05), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, o))


def train_net(n, steps, loss, wd=3e-2):
    opt = torch.optim.AdamW(n.parameters(), 3e-3, weight_decay=wd)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, steps)
    for _ in range(steps):
        opt.zero_grad()
        loss(n).backward()
        opt.step()
        schedule.step()
    return n.eval()


def tensor(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


class Ensemble:
    """Five networks on scaled inputs. Missing targets (nan) are ignored; column `binary` is a probability (logit)."""

    @classmethod
    def fit(cls, x, y, groups, binary=None, steps=2500, seed=0):
        torch.manual_seed(seed)
        self, rng = cls(), np.random.default_rng(seed)
        self.mx, self.sx, self.my, self.sy = x.mean(0), x.std(0) + 1e-6, np.nanmean(y, 0), np.nanstd(y, 0) + 1e-9
        is_binary = torch.zeros(y.shape[1], dtype=torch.bool)
        if binary is not None:
            self.my[binary], self.sy[binary], is_binary[binary] = 0.0, 1.0, True
        q, ok, target = tensor((x - self.mx) / self.sx), tensor(np.isfinite(y)), torch.nan_to_num(tensor((y - self.my) / self.sy))
        names, where = np.unique(groups, return_inverse=True)
        self.nets = []
        for _ in range(MEMBERS):                               # every member sees another random selection of the dough batches
            w = tensor(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))[where])[:, None]

            def loss(n):
                j = torch.randint(0, len(q), (512,))
                p = n(q[j])
                e = torch.where(is_binary, nn.functional.binary_cross_entropy_with_logits(p, target[j], reduction="none"),
                                nn.functional.smooth_l1_loss(p, target[j], reduction="none"))
                return (e * ok[j] * w[j]).sum() / (ok[j] * w[j]).sum()
            self.nets.append(train_net(net(x.shape[1], y.shape[1]), steps, loss))
        return self

    def __call__(self, x, only=None):
        """(members, n, outputs), or (n, outputs) of member `only`."""
        with torch.no_grad():
            q = tensor((x - self.mx) / self.sx).clamp(-5, 5)
            p = np.stack([n(q).numpy() for n in self.nets]) if only is None else self.nets[only](q).numpy()
        return p * self.sy + self.my


class Miscount:
    """Five networks: probabilities of the four counting errors and the mean of the remaining error; its spread by turns."""
    EDGES = np.array([1.0, 2.0, 2.4, 2.8, 3.2])

    @classmethod
    def fit(cls, x, kind, rest, steps=2500, seed=0):
        torch.manual_seed(seed)
        self = cls()
        self.mx, self.sx = x.mean(0), x.std(0) + 1e-6
        q, k, e = tensor((x - self.mx) / self.sx).clamp(-5, 5), torch.as_tensor(kind), tensor(rest / 0.05)
        self.nets = []
        for _ in range(MEMBERS):
            own = torch.randint(0, len(q), (len(q),))

            def loss(n):
                j = own[torch.randint(0, len(q), (1024,))]
                p = n(q[j])
                return nn.functional.cross_entropy(p[:, :4], k[j]) + 0.3 * nn.functional.smooth_l1_loss(p[:, 4], e[j])
            self.nets.append(train_net(net(x.shape[1], 5), steps, loss))
        off, part = np.abs(rest - np.mean([self(x, i)[1] for i in range(MEMBERS)], 0)), np.searchsorted(self.EDGES, x[:, 9])
        self.sd = np.array([np.percentile(off[part == i], 68) for i in range(len(self.EDGES) + 1)])
        return self

    def __call__(self, x, member):
        """(n, 4) probabilities and (n,) mean remaining error."""
        with torch.no_grad():
            p = self.nets[member](tensor((x - self.mx) / self.sx).clamp(-5, 5))
        return torch.softmax(p[:, :4], -1).numpy(), p[:, 4].numpy() * 0.05


def save(model, path):
    pack = lambda m: {k: torch.as_tensor(v) for k, v in vars(m).items() if k != "nets"} | dict(nets=[n.state_dict() for n in m.nets])
    torch.save(dict(outcome=pack(model["outcome"]), camera=pack(model["camera"]), miscount=pack(model["miscount"]),
                    back_sd=model["back_sd"], camera_sd=torch.as_tensor(model["camera_sd"])), path)


def load(path=X.HERE / "weights" / "fast_model.pt"):
    d = torch.load(path, weights_only=True)

    def unpack(cls, q):
        m = cls()
        for k, v in q.items():
            if k != "nets":
                setattr(m, k, v.numpy())
        m.nets = []
        for s in q["nets"]:
            n = net(s["0.weight"].shape[1], s["5.weight"].shape[0])
            n.load_state_dict(s)
            m.nets.append(n.eval())
        return m
    return dict(outcome=unpack(Ensemble, d["outcome"]), camera=unpack(Ensemble, d["camera"]), miscount=unpack(Miscount, d["miscount"]),
                back_sd=d["back_sd"], camera_sd=d["camera_sd"].numpy())


# ---------------------------------------------------------------- the model as an environment
class FastTwist:
    """n pieces at once, same observations and actions as the disturbed MPM environment of exam.py."""

    def __init__(self, model, mass_scale=1.0, seed=0):
        self.m, self.mass_scale, self.rng = model, mass_scale, np.random.default_rng(seed)

    def reset(self, pieces, dist):
        self.pieces, self.d, self.n, self.h = pieces, dist, len(pieces["span"]), hidden(pieces)
        self.st, self.k, self.action = start_state(pieces["span"]), 0, np.zeros((self.n, 3))
        self.path = [self.st]
        self.offset = self.rng.standard_normal((self.n, 4)) * self.m["camera_sd"] * 0.8          # per piece
        self.error, self.member = np.zeros(self.n), 0
        return self._observe(np.zeros(self.n))

    def _observe(self, rate):
        st, r, span, mis = self.st, self.rng, self.pieces["span"], self.m["miscount"]
        cam = self.m["camera"](state_inputs(self.h, st, rate, span), int(r.integers(MEMBERS)))
        cam = cam + self.offset + r.standard_normal((self.n, 4)) * self.m["camera_sd"] * 0.6
        p, rest = mis(miscount_inputs(self.h, st, rate, span, self.error, self.mass_scale), self.member)
        u = r.uniform(size=self.n)
        self.error = ((u[:, None] > np.cumsum(p, 1)[:, :3]).sum(1) - 1.0) * (self.k > 0)
        if self.k == 0:
            self.member = int(r.integers(MEMBERS))
        spread = r.standard_normal(self.n) * mis.sd[np.searchsorted(mis.EDGES, st["true"])]
        counted = st["true"] + rest * (self.k > 0) + spread + 0.5 * self.error
        o = dict(zip(("width", "top", "low", "side"), cam.T)) | dict(length=st["length"], cmd=st["cmd"], lift=st["lift"], act=self.action.copy())
        return X.observe(self.d, self.k, o, counted)

    def step(self, action):
        a = np.clip(X.drive(self.d, np.asarray(action, float)), E.A_LOW, E.A_HIGH)
        a = self.action + np.clip(a - self.action, -E.A_RATE, E.A_RATE)
        before = self.st["true"]
        self.st = move(self.st, self.action, a, self.d["delay"], self.d["grip"][:, self.k])
        self.path.append(self.st)
        self.action, self.k = a, self.k + 1
        return self._observe((self.st["true"] - before) / DT)

    def springback(self):
        """(members, n) springback if the piece were released now."""
        path = {k: np.stack([s[k] for s in self.path]) for k in self.st}
        return self.m["outcome"](path_inputs(self.h, path, self.mass_scale))

    def result(self):
        """Per piece: cautious success probability (mean minus spread of the networks), mean probability, final turns."""
        from scipy.special import ndtr
        q, s = self.springback(), self.m["back_sd"]
        t = self.st["true"] - q[..., 0]
        p = (ndtr((S.TARGET + S.TOLERANCE - t) / s) - ndtr((S.TARGET - S.TOLERANCE - t) / s)) / (1 + np.exp(-q[..., 1]))
        return p.mean(0) - p.std(0), p.mean(0), t.mean(0)


def rollout(env, pieces, dist, controller):
    o = env.reset(pieces, dist)
    controller.start(env.n)
    for _ in range(X.STEPS):
        o = env.step(controller.act(o))
    return env.result()


def evaluate(model, controller, seed=99991, n=3000, mass_scale=1.0):
    rng = np.random.default_rng(seed)
    pieces = E.sample_pieces(rng, n)
    return rollout(FastTwist(model, mass_scale, seed), pieces, X.draw(rng, n), controller)


def reward(result):
    """Cautious success probability, plus a slope towards the right number of turns."""
    return (result[0] + 0.15 * np.exp(-np.abs(result[2] - S.TARGET) / 0.3)).astype(np.float32)


# ---------------------------------------------------------------- fit to the recorded episodes
def tables(d):
    """data/episodes.npz -> training tables. Episodes have 12 to 19 decisions; the rest of the arrays is nan."""
    d = {k: (v.astype(float) if v.dtype.kind == "f" else v) for k, v in d.items()}
    out, cam, mis, rule = [], [], [], []
    for T in np.unique(d["steps"]):
        i = d["steps"] == T
        pieces, h = {k: d[k][i] for k in HIDDEN}, None
        h, ms, batch, span = hidden(pieces), d["mass_scale"][i], d["batch"][i], pieces["span"]
        act, share, st = d["act"][i, :T], d["share"][i, :T], start_state(span)
        path, old = [st], np.zeros((i.sum(), 3))
        for k in range(T):
            st = move(st, old, act[:, k], d["delay"][i], share[:, k])
            path.append(st)
            old = act[:, k]
        whole = {k: np.stack([s[k] for s in path]) for k in st}
        out.append((path_inputs(h, whole, ms), np.column_stack([d["back"][i], d["shape_ok"][i]]), batch))
        counted, previous = d["counted"][i, :T], np.zeros(i.sum())
        for k in range(T):
            st, rate = path[k + 1], (path[k + 1]["true"] - path[k]["true"]) / DT
            cam.append((state_inputs(h, st, rate, span), d["camera"][i, k], batch))
            seen = d["has_count"][i]                           # one early recording did not keep the plain count
            if not seen.any():
                continue
            e = np.nan_to_num(counted[:, k] - st["true"])
            c = np.clip(np.round(e / 0.5), -1, 2)
            ok = seen & np.isfinite(counted[:, k]) & (np.abs(e - 0.5 * c) < 0.25)
            mis.append((miscount_inputs(h, st, rate, span, previous, ms)[ok], (c[ok] + 1).astype(int), (e - 0.5 * c)[ok], batch[ok]))
            f = X.miscount_features(st["true"], span - st["length"], st["lift"], act[:, k, 0], d["camera"][i, 0, 0])
            rule.append((f[ok], (previous[ok] + 1).astype(int), (c[ok] + 1).astype(int)))
            previous = c
    return tuple([np.concatenate(q) for q in zip(*t)] for t in (out, cam, mis, rule))


def auc(p, y):
    from scipy.stats import rankdata
    r, a = rankdata(p), y > 0.5
    return (r[a].sum() - a.sum() * (a.sum() + 1) / 2) / max(a.sum() * (~a).sum(), 1)


def fit(d, seed=0):
    """Checks on held-out dough batches, then the final fit on everything. Returns the model and the miscount model of the rule."""
    from sklearn.linear_model import LogisticRegression
    (x, y, g), (cx, cy, cg), (mx, mk, me, mg), (rx, before, now) = tables(d)
    names = np.random.default_rng(seed).permutation(np.unique(g))
    back, shape, cam, many = np.full(len(x), np.nan), np.zeros(len(x)), np.full(cy.shape, np.nan), np.zeros(len(mx))
    for q in range(4):
        t, c, m = (np.isin(v, names[q::4]) for v in (g, cg, mg))
        p = Ensemble.fit(x[~t], y[~t], g[~t], 1, 1200, seed + q)(x[t])
        back[t], shape[t] = y[t, 0] - p[..., 0].mean(0), (1 / (1 + np.exp(-p[..., 1]))).mean(0)
        cam[c] = cy[c] - Ensemble.fit(cx[~c], cy[~c], cg[~c], None, 600, seed + q)(cx[c]).mean(0)
        if m.any():
            w = Miscount.fit(mx[~m], mk[~m], me[~m], 1200, seed + q)
            many[m] = np.mean([w(mx[m], i)[0][:, 2:].sum(1) for i in range(MEMBERS)], 0)
    print("held-out dough batch | springback error rms | shape criteria AUC | images above 2.2 turns that count too many: predicted, true")
    for s in np.unique(g):
        a, b = g == s, (mg == s) & (mx[:, 9] > 2.2)
        print(f"  {s}, {a.sum():4d} episodes | {np.sqrt(np.nanmean(back[a] ** 2)):.3f} turns | {auc(shape[a], y[a, 1]):.2f} | " +
              (f"{many[b].mean():.2f}, {(mk[b] >= 2).mean():.2f}" if b.any() else "not recorded"))
    model = dict(outcome=Ensemble.fit(x, y, g, 1, seed=seed), camera=Ensemble.fit(cx, cy, cg, None, 1500, seed), miscount=Miscount.fit(mx, mk, me, seed=seed),
                 back_sd=float(np.sqrt(np.nanmedian(back ** 2) / 0.455)), camera_sd=np.nanpercentile(np.abs(cam), 68, axis=0))
    W = np.zeros((4, rx.shape[1], 4))
    for i in range(4):
        l = LogisticRegression(fit_intercept=False, max_iter=3000).fit(rx[before == i], now[before == i])
        W[i][:, l.classes_] = l.coef_.T
        W[i][0, [k for k in range(4) if k not in l.classes_]] = -30
    return model, W


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    out = X.HERE / "runs"
    out.mkdir(exist_ok=True)
    model, W = fit(dict(np.load(X.HERE / "data" / "episodes.npz")))
    save(model, out / "fast_model.pt")
    (out / "miscount.json").write_text(json.dumps(dict(w=W.tolist())))
    print("saved to", out)


if __name__ == "__main__":
    main()
