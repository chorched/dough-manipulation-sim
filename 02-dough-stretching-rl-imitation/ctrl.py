import numpy as np
from rod import *

TARGET = 2.5 * L0
T_MAX = 15.0
A0 = np.pi * R0**2


def run(p, policy, seed=1, record=False):
    rng = np.random.default_rng(seed)
    env = TwoArm(p, rng)
    B = env.rod.B
    done_t = np.full(B, np.nan)
    st = dict(t=0.0)
    hist = []
    while env.t < T_MAX:
        L = env.x[:, 1] - env.x[:, 0]
        F = env.rod.F
        reached = L >= TARGET
        done_t = np.where(np.isnan(done_t) & reached & ~env.rod.torn, env.t, done_t)
        v = policy(env.t, L, F, st)  # total stretch speed (B,)
        v = np.where(reached | env.rod.torn, 0.0, np.clip(v, 0, 0.15))
        env.step(np.stack([v / 2, v / 2], 1))
        if record:
            hist.append((env.t, L.copy(), F.copy()))
        if (reached | env.rod.torn).all():
            break
    ok = ~env.rod.torn & ~np.isnan(done_t)
    return dict(
        success=ok.mean(),
        torn=env.rod.torn.mean(),
        t=np.nanmean(np.where(ok, done_t, np.nan)),
        hist=hist,
        ok=ok,
        done_t=done_t,
    )


def fixed(rate):
    return lambda t, L, F, st: np.full_like(L, rate)


def stress_reg(sig_ref_fn, k=3e-6, probe_T=0.0, probe_v=0.03):
    """stretch speed from stress error, uniform-area stress estimate sigma = F*L/(A0*L0)"""

    def pol(t, L, F, st):
        if t < probe_T:
            st.setdefault("L", []).append(L.copy())
            st.setdefault("F", []).append(F.copy())
            return np.full_like(L, probe_v)
        sig = F * L / (A0 * L0)
        sref = sig_ref_fn(st)
        return (
            k * (sref - sig) / 1.0 * 1e3 * 1e-3 * 1e0 + 0 * L
            if False
            else np.clip(k * (sref - sig) * 1e0, 0, 0.15) * 1e0 + 0 * L
        )

    return pol


def identify_E(st):
    """least-squares slope of F vs L over the probe -> E = slope * L0 / A0"""
    if "E" not in st:
        Lh = np.array(st["L"])
        Fh = np.array(st["F"])
        m = Fh > 0.05
        Lc = Lh - Lh.mean(0)
        Fc = Fh - Fh.mean(0)
        slope = (Lc * Fc).sum(0) / (Lc**2).sum(0)
        st["E"] = slope * L0 / A0
    return st["E"]
