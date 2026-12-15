"""Gym-like vectorised stretching environment for RL / imitation. Control period 50 ms."""

import numpy as np
from rod import *
from ctrl import TARGET, T_MAX, A0

SUB = 10
VMAX = 0.12


class StretchEnv:
    def __init__(self, B, seed=0, drift=1.0):
        self.B = B
        self.rng = np.random.default_rng(seed)
        self.drift = drift

    def reset(self):
        self.p = sample_batch(self.rng, self.B, self.drift)
        self.sb_prior = 2.1e4  # median strength of the nominal batch population (known prior)
        self.env = TwoArm(self.p, self.rng)
        self.v = np.zeros(self.B)
        self.Fprev = np.zeros(self.B)
        self.done = np.zeros(self.B, bool)
        self.t = 0.0
        return self.obs()

    def obs(self):
        e = self.env
        L = e.x[:, 1] - e.x[:, 0]
        F = e.rod.F
        sig = F * L / (A0 * L0)
        return np.stack(
            [np.full(self.B, self.t / T_MAX), L / L0 - 1, sig / self.sb_prior, (F - self.Fprev) / 1.0, self.v / VMAX], 1
        ).astype(np.float32)

    def step(self, a):  # a in [-1,1] -> speed
        v = (np.clip(a, -1, 1) + 1) / 2 * VMAX
        v = np.where(self.done, 0.0, v)
        self.v = v
        self.Fprev = self.env.rod.F.copy()
        for _ in range(SUB):
            self.env.step(np.stack([v / 2, v / 2], 1))
        self.t += SUB * DT
        L = self.env.x[:, 1] - self.env.x[:, 0]
        torn = self.env.rod.torn
        reached = (L >= TARGET) & ~torn
        timeout = self.t >= T_MAX
        newly = ~self.done & (torn | reached | timeout)
        r = np.where(self.done, 0.0, -SUB * DT)  # -1 per second of cycle time
        r = (
            r
            + np.where(newly & reached, 5.0, 0)
            + np.where(newly & torn, -getattr(self, "tear_pen", 10.0), 0)
            + np.where(newly & timeout & ~reached & ~torn, -10.0, 0)
        )
        info = dict(newly=newly, reached=reached, torn=torn, t=self.t)
        self.done |= newly
        return self.obs(), r, self.done.copy(), info
