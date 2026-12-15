"""1-D viscoplastic dough rod stretched by two arms (vectorised over B batches of dough).
Rod = n series segments, each conserves volume. Elastic part linear in strain, plastic flow
eps_p_dot = sigma / eta(eps_p), eta = eta0 * exp(h * eps_p)  (strain hardening).
Thin segments carry the same force at higher stress -> they flow faster -> necking.
Tear when any segment's true stress exceeds sigma_b."""

import numpy as np

N_SEG = 20
DT = 0.005
L0 = 0.20
R0 = 0.02  # 20 cm long, 2 cm radius piece
M_ARM = 2.0  # effective mass per arm along stretch axis


def sample_batch(rng, B, drift=1.0):
    """dough parameters for B pieces; drift scales the batch-to-batch spread"""

    def lu(lo, hi):
        return np.exp(rng.uniform(np.log(lo), np.log(hi), B))

    p = dict(
        E=4e4 * lu(1 / (1 + 0.6 * drift), 1 + 0.6 * drift),  # Pa
        eta0=2.5e4 * lu(1 / (1 + 1.0 * drift), 1 + 1.0 * drift),  # Pa s
        h=rng.uniform(1.5, 3.0, B),
        sb=None,
        nonu=rng.uniform(0.01, 0.06, B),
    )  # cross-section non-uniformity
    # ASSUMPTION: strength correlates with stiffness (stronger gluten network -> stiffer and stronger),
    # with 15 % lognormal scatter. This is what makes online identification of E useful.
    p["sb"] = 0.5 * p["E"] * np.exp(0.15 * rng.standard_normal(B))
    return p


class Rod:
    def __init__(self, p, rng):
        self.p = p
        B = len(p["E"])
        self.B = B
        V = np.pi * R0**2 * L0 / N_SEG
        a = 1 + p["nonu"][:, None] * rng.standard_normal((B, N_SEG))
        self.V = V * np.clip(a, 0.8, 1.2)  # segment volumes (thin spots)
        self.lp = np.full((B, N_SEG), L0 / N_SEG)  # plastic (rest) lengths
        self.torn = np.zeros(B, bool)
        self.F = np.zeros(B)

    def force(self, L):
        lp = self.lp
        c = lp**2 / (self.V * self.p["E"][:, None])  # compliance per segment
        F = (L - lp.sum(1)) / c.sum(1)
        return np.maximum(F, 0)  # rod can't push (it buckles)

    def step(self, L):
        F = np.where(self.torn, 0.0, self.force(L))
        A = self.V / self.lp
        sig = F[:, None] / A
        eta = self.p["eta0"][:, None] * np.exp(self.p["h"][:, None] * np.log(self.lp * N_SEG / L0 + 1e-9).clip(0))
        self.lp = self.lp * np.exp(sig / eta * DT)
        self.torn |= (sig > self.p["sb"][:, None]).any(1)
        self.F = np.where(self.torn, 0.0, F)
        self.sig_max = sig.max(1)
        return self.F


class TwoArm:
    """two arms along the stretch axis, each an impedance-controlled mass; dough force pulls them together.
    u = command for each arm: reference velocity; inner loop = impedance (K, D) around integrated reference."""

    def __init__(self, p, rng, K=4000.0, D=150.0, lag_R=0.0):
        self.rod = Rod(p, rng)
        B = self.rod.B
        self.x = np.stack([np.full(B, -L0 / 2), np.full(B, L0 / 2)], 1)
        self.v = np.zeros((B, 2))
        self.xr = self.x.copy()
        self.K, self.D = K, D
        self.t = 0.0

    def step(self, vref):  # vref: (B,2) outward speed for left/right arm (>0 means stretching)
        self.xr += np.stack([-vref[:, 0], vref[:, 1]], 1) * DT
        L = self.x[:, 1] - self.x[:, 0]
        F = self.rod.step(L)
        fd = np.stack([F, -F], 1)  # dough pulls left arm right (+), right arm left (-)
        u = self.K * (self.xr - self.x) - self.D * self.v
        a = (u + fd) / M_ARM
        self.v += a * DT
        self.x += self.v * DT
        self.t += DT
        return L, F
