"""Twisting two dough strands with two grippers, 5 decisions per second. Simulation only.

Kept apart so that nothing hidden reaches a controller:
  observation     features of a noisy depth image, the commanded gripper motion, the last action
  action          relative turn rate [turns/s], feed factor (1 = the grippers follow the shortening of the helix),
                  lifting speed [m/s]; clipped and rate-limited here
  randomisation   sample_pieces(): material, size, stickiness, friction, grip slip, delay
"""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import warp as wp

import camera
import dough
import mpm
import strands as S

# Assumed ranges, fixed before the first evaluation. The first two are log-uniform, the others uniform.
RANGES = dict(s_G=(0.5, 2.0), s_y=(3 ** -0.5, 3 ** 0.5), s_h=(0.7, 1.4), s_e=(0.7, 1.4), d_md=(-0.1, 0.1),   # material
              dia=(0.9, 1.1), adh=(500.0, 1500.0), mu_table=(0.1, 0.3),      # diameter, strand tack [Pa], bench friction
              span=(0.137, 0.167),                                           # distance between the grippers [m]
              grip=(0.75, 1.0),                                              # share of the gripper turn the dough gets
              delay=(1, 4))                                                  # command delay in ticks of 20 ms
MATERIAL = ("s_G", "s_y", "s_h", "s_e", "d_md")
GRIP_STD = 0.05                                  # fluctuation of the grip share from decision to decision
DT, TICKS, STEPS = 0.2, 10, 12                   # decision period [s], ticks per decision, decisions per piece
A_LOW, A_HIGH = np.array([0.0, 0.0, -0.03]), np.array([2.5, 1.2, 0.03])
A_RATE = np.array([1.5, 0.6, 0.03])              # largest change per decision
LIFT_MAX = 0.02


def sample_pieces(rng, n):
    """n random pieces: dict of arrays."""
    v = {}
    for k, (lo, hi) in RANGES.items():
        v[k] = np.exp(rng.uniform(np.log(lo), np.log(hi), n)) if k in ("s_G", "s_y") else rng.uniform(lo, hi, n)
    v["delay"] = rng.integers(RANGES["delay"][0], RANGES["delay"][1] + 1, n)
    v["grip_seed"] = rng.integers(0, 2 ** 31, n)
    return v


def take(pieces, index):
    return {k: v[index] for k, v in pieces.items()}


class TwistEnv:
    """B pieces in parallel: reset(pieces) -> obs, step(action) -> obs, finish() -> one result per piece."""

    def __init__(self, B, dx=0.003, mass_scale=1.0, cfl=0.24, seed=0, device="cuda:0"):
        self.B, self.h, self.device = B, dx / 2, device
        self.P = dough.nominal()
        dt = mpm.stable_dt(dough.vary(self.P, s_G=RANGES["s_G"][1]), dx, mass_scale, cfl=cfl)
        bench = dict(type=mpm.BOX, prm=(0.01, 0.06, 0.25), mu=0.2, adh=0.0)
        self.sim = S.GrippedMPM(B, (-0.030, -0.042, -0.012), (0.045, 0.042, S.LENGTH + 0.015), dx, np.stack([self.P] * B),
                                [bench], dt, ms=mass_scale, nf=2, mu_field=0.3, adh_field=1000.0, device=device)
        self.rest, self.strand = S.lying_pair(self.h)
        self.n = len(self.rest)
        env = np.repeat(np.arange(B), self.n)
        self.sim.set_particles(np.tile(self.rest, (B, 1)), env, env, np.full(B * self.n, self.h ** 3), fid=np.tile(self.strand, B))
        self.sim.gdir = np.array([-1.0, 0.0, 0.0])
        q = np.zeros((B, 1, 4))
        q[..., 3] = 1
        zero = np.zeros((B, 1, 3))
        self.sim.set_tools(pos=np.tile([[[S.BENCH_X - 0.01, 0.0, 0.12]]], (B, 1, 1)), quat=q, vel=zero, omega=zero)
        self.sim.setup_grips(max(2, round(0.009 / dx)) * dx)
        self.n0 = np.histogram(self.rest[self.strand == 0][:, 2], bins=np.arange(0.05, 0.2, 0.006))[0].mean()
        self.counter = camera.TurnCounter(device)
        self.gen = torch.Generator(device).manual_seed(seed)
        self.pool = ThreadPoolExecutor(8)
        self.recorder = None                     # called as recorder(self) after every tick, for videos

    def particles(self):
        return self.sim.positions().reshape(self.B, self.n, 3)

    def reset(self, pieces):
        s, B, self.pieces = self.sim, self.B, pieces
        d = pieces["dia"]
        s.set_materials(np.stack([dough.vary(self.P, **{k: pieces[k][b] for k in MATERIAL}) for b in range(B)]))
        s.x.assign(np.concatenate([self.rest * [v, v, 1.0] for v in d]).astype(np.float32))
        s.vol.assign(np.repeat(self.h ** 3 * d ** 2, self.n).astype(np.float32))
        for a in (s.v, s.C, s.E, s.ep):
            a.zero_()
        s.J.fill_(1.0)
        s.adh_field.assign(pieces["adh"].astype(np.float32))
        s.set_contact(mu=pieces["mu_table"].reshape(B, 1))
        self.z = np.stack([np.full(B, S.Z_LEFT), S.Z_LEFT + pieces["span"]], 1)
        self.lift, self.commanded, self.turned = np.zeros(B), np.zeros(B), np.zeros(B)
        self.action, self.k = np.zeros((B, 3)), 0
        self.seen, self.commanded_seen = np.zeros(B), np.zeros(B)
        noise = np.stack([np.random.default_rng(i).standard_normal(STEPS) for i in pieces["grip_seed"]])
        self.grip_share = np.clip(pieces["grip"][:, None] * (1 + GRIP_STD * noise), 0, 1)
        s.grip(self.z)
        self._hold(0.2)
        return self.observe()

    def _hold(self, t):
        zero = np.zeros((self.B, 2))
        self.sim.move_grips(zero, zero, zero)
        self._advance(t)

    def _advance(self, t):
        self.sim.advance(t)
        if self.recorder:
            self.recorder(self)

    def observe(self):
        """What a controller may see."""
        x = wp.to_torch(self.sim.x).view(self.B, self.n, 3)
        H = camera.render(x, self.h, S.LENGTH + 0.01, self.gen)
        self.image = H                           # for the depth policy of learning/, which reads the image itself
        lo, hi = (torch.as_tensor(v, device=self.device, dtype=torch.float32) for v in (self.z[:, 0] + S.JAW / 2, self.z[:, 1] - S.JAW / 2))
        turns, width, top, low, side = self.counter.features(H, lo, hi).cpu().numpy().astype(float).T
        self.counted = turns                     # what this image alone says, before the half turns are resolved
        # A tight twist leaves half turns open in a single image: take the reading nearest to the last one plus what the
        # encoders say has been added since, scaled by the grip share seen so far.
        share = np.where(self.commanded > 0.5, np.clip(self.seen / np.maximum(self.commanded_seen, 1e-6), 0.6, 1.0), 0.9) if self.k else 1.0
        guess = self.seen + share * (self.commanded - self.commanded_seen)
        self.seen = turns + 0.5 * np.round((guess - turns) / 0.5)
        self.commanded_seen = self.commanded.copy()
        return dict(turns=self.seen.copy(), width=width, top=top - self.lift, low=low - self.lift, side=side,
                    length=self.z[:, 1] - self.z[:, 0], cmd=self.commanded.copy(), lift=self.lift.copy(),
                    step=np.full(self.B, self.k / STEPS), act=self.action.copy())

    def step(self, action):
        a = np.clip(np.asarray(action, float), A_LOW, A_HIGH)
        a = self.action + np.clip(a - self.action, -A_RATE, A_RATE)
        share, tick = self.grip_share[:, self.k], DT / TICKS
        for i in range(TICKS):
            u = np.where((i >= self.pieces["delay"])[:, None], a, self.action)            # late commands: old ones go on
            free = self.z[:, 1] - self.z[:, 0] - S.JAW
            v = np.array([S.closing_speed(c, r, l) for c, r, l in zip(self.commanded, u[:, 0], free)])
            v = np.where(free > 0.05, np.clip(u[:, 1] * v, 0, 0.15), 0.0)
            up = self.lift + u[:, 2] * tick
            vx = np.where((up >= 0) & (up <= LIFT_MAX), u[:, 2], 0.0)
            w = 2 * math.pi * u[:, 0] / 2 * share                                          # each gripper does half
            self.sim.move_grips(np.stack([-w, w], 1), np.stack([v / 2, -v / 2], 1), np.repeat(vx[:, None], 2, 1))
            self._advance(tick)
            self.commanded += u[:, 0] * tick
            self.turned += u[:, 0] * share * tick
            self.lift += vx * tick
            self.z += np.stack([v, -v], 1) / 2 * tick
        self.action, self.k = a, self.k + 1
        return self.observe()

    def finish(self, rest=1.0):
        """Stop, open the grippers, wait `rest` seconds and judge every piece."""
        self._hold(0.2)
        before, z = self.particles().copy(), self.z.copy()
        self.sim.release()
        if self.recorder:
            for _ in range(50):
                self._advance(rest / 50)
        else:
            self.sim.advance(rest)
        after = self.particles()

        def one(b):
            lo, hi = z[b, 0] + S.JAW / 2, z[b, 1] - S.JAW / 2
            try:
                m = S.measure(after[b], self.strand, lo, hi, self.n0, self.h)
                held = S.twist_turns(before[b], self.strand, z[b, 0], z[b, 1])
                lost = self.turned[b] - held
                if abs(lost) >= 0.8 and abs(self.turned[b] - m["turns"]) < 0.9:
                    lost = 0.0                   # the slices miscounted the tight gripped state: no turn is missing now
                ok = {k: bool(v) for k, v in S.judge(m, lost).items()}
            except Exception as err:             # torn apart: a slice is empty
                m, ok = dict(turns=float("nan"), error=str(err)), dict(intact=False)
            m.update(cmd=float(self.commanded[b]), true=float(self.turned[b]), length=float(hi - lo))
            return dict(metrics=m, ok=ok, success=all(ok.values()))

        with np.errstate(all="ignore"):
            return list(self.pool.map(one, range(self.B)))
