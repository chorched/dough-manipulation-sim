"""Press-to-thickness task on the MuJoCo elasto-plastic dough plant.
Goal: final (after release and springback) dough height = target, in short cycle time, without force overload.
The policy only sees what a robot cell has: tool position (encoder), wrist force (noisy, biased),
initial dough height from a camera/laser (noisy), the target, time. Material is unknown -> must be inferred."""

import numpy as np
from dough import Plant, TOOL_Z0, TOOL_HALF, DT

CTRL = 10  # substeps per control step -> 50 Hz
VMAX = 0.03  # 30 mm/s
T_MAX = 2.0
F_LIM = 80.0
NOMINAL = dict(young=6e4, yld=0.035, damping=0.02, fric=0.8, gain=1.0, lat=0, fnoise=0.0, fbias=0.0, hnoise=0.0)


def sample_params(rng, dr="full"):
    p = dict(NOMINAL)
    if dr in ("mat", "full", "wide"):
        w = 1.5 if dr == "wide" else 1.0
        p["young"] = float(np.exp(rng.uniform(np.log(3e4 / w), np.log(1.2e5 * w))))
        p["yld"] = float(rng.uniform(0.02, 0.06 * w))
        p["damping"] = float(rng.uniform(0.01, 0.04))
        p["fric"] = float(rng.uniform(0.5, 1.0))
    if dr == "calib":  # range identified from 16 real-plant probe presses (calib.py), widened ~20 %
        p["young"] = float(np.exp(rng.uniform(np.log(1.2e4), np.log(9e4))))
        p["yld"] = float(rng.uniform(0.025, 0.10))
        p["damping"] = float(rng.uniform(0.01, 0.04))
        p["fric"] = float(rng.uniform(0.5, 1.0))
    if dr in ("full", "wide", "calib"):
        p["gain"] = float(rng.uniform(0.8, 1.2))
        p["lat"] = int(rng.integers(0, 3))
        p["fnoise"] = 0.3
        p["fbias"] = float(rng.uniform(-0.5, 0.5))
        p["hnoise"] = 0.0002
    return p


class PressEnv:
    OBS = 12

    def __init__(self, fid="sim", dr="full", seed=0):
        self.plant = Plant(fid)
        self.dr = dr
        self.rng = np.random.default_rng(seed)

    def reset(self, params=None, target_ratio=None):
        r = self.rng
        self.p = params or sample_params(r, self.dr)
        pl = self.plant
        pl.set_params(self.p["young"], self.p["yld"], self.p["damping"], self.p["fric"], self.p["gain"])
        self.h0 = pl.reset()
        self.h0m = self.h0 + r.normal(0, self.p["hnoise"]) if self.p["hnoise"] else self.h0
        self.ratio = target_ratio if target_ratio is not None else float(r.uniform(0.80, 0.92))
        self.htgt = self.ratio * self.h0
        self.q = self.h0m + 0.002 - (TOOL_Z0 - TOOL_HALF)
        pl.d.qpos[0] = self.q
        self.t = 0.0
        self.Fmax = 0.0
        self.F = 0.0
        self.v = 0.0
        self.a_prev = 0.0
        self.cmd_shift = getattr(self, "next_shift", 0.0)
        self.queue = [np.zeros(2)] * self.p["lat"]
        self.hist = [(0.0, 0.0)] * 3
        self.cmax = 0.0
        return self.obs()

    def comp(self):  # measured compression of the tool relative to the measured initial height
        return (self.h0m - self.plant.tool_bottom()) / self.h0m

    def meas_F(self):
        return self.F + self.p["fbias"] + (self.rng.normal(0, self.p["fnoise"]) if self.p["fnoise"] else 0.0)

    def obs(self):
        c = self.comp()
        Fm = self.meas_F()
        self.hist = self.hist[1:] + [(c, Fm)]
        h = np.array(self.hist)
        return np.array(
            [
                self.t / T_MAX,
                c * 5,
                (1 - self.ratio + self.cmd_shift) * 5,
                Fm / 20,
                self.Fmax / 20,
                self.v / VMAX,
                self.a_prev,
                self.cmax * 5,
                h[0, 0] * 5,
                h[1, 0] * 5,
                h[0, 1] / 20,
                h[1, 1] / 20,
            ],
            np.float32,
        )

    def step(self, a):
        a = np.clip(np.asarray(a, np.float64), -1, 1)
        self.queue.append(a)
        a_eff = self.queue.pop(0)
        self.v = float(a_eff[0]) * VMAX
        self.a_prev = float(a[0])
        for _ in range(CTRL):
            self.q -= self.v * DT
            self.F = self.plant.step(self.q)
        self.t += CTRL * DT
        self.Fmax = max(self.Fmax, self.F)
        self.cmax = max(self.cmax, self.comp())
        r = -0.5 * CTRL * DT
        release = (a_eff[1] > 0 and self.t >= 0.1) or self.t >= T_MAX - 1e-9
        info = {}
        if self.F > F_LIM:
            return self.obs(), r - 10.0, True, dict(abort=True, err=np.nan, t=self.t, Fmax=self.Fmax, ok=False)
        if release:
            hf = self.plant.park_and_settle(200)
            err = (hf - self.htgt) * 1e3  # mm
            ok = abs(err) < 0.4
            r += -2.0 * min(abs(err), 5.0) + (4.0 if ok else 0.0) - (2.0 if self.t >= T_MAX - 1e-9 else 0.0)
            return self.obs(), r, True, dict(abort=False, err=err, t=self.t, Fmax=self.Fmax, ok=ok)
        return self.obs(), r, False, info
