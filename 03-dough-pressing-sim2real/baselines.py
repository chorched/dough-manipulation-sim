"""Scripted controllers using the same observations a real cell has."""

import numpy as np


class Naive:  # press to the target, release (ignores springback)
    def __init__(s, offset=0.0, speed=1.0):
        s.offset = offset
        s.speed = speed

    def reset(s):
        pass

    def act(s, o):
        c, tc = o[1] / 5, o[2] / 5
        if c < tc + s.offset:
            return np.array([s.speed, -1.0])
        return np.array([0.0, 1.0])


class TwoStroke:
    """classical adaptive: stroke 1 to the target, back off until the force vanishes (tool rides on the
    rebounding top -> measures springback directly), then stroke 2 deeper by the measured springback."""

    def __init__(s, k=1.0, offset=0.0):
        s.k = k
        s.offset = offset

    def reset(s):
        s.ph = 0
        s.sb = 0.0

    def act(s, o):
        c, tc, F = o[1] / 5, o[2] / 5, o[3] * 20
        if s.ph == 0:
            if c < tc + s.offset:
                return np.array([1.0, -1.0])
            s.ph = 1
            s.cpress = c
            return np.array([0.0, -1.0])
        if s.ph == 1:
            if F > 0.8:
                return np.array([-0.15, -1.0])
            s.sb = s.cpress - c
            s.ph = 2
            s.goal = tc + s.offset + s.k * s.sb
            return np.array([0.0, -1.0])
        if c < s.goal:
            return np.array([0.6, -1.0])
        return np.array([0.0, 1.0])


def run(env, ctrl, n, seed=0, params_list=None, targets=None):
    out = []
    for i in range(n):
        o = env.reset(
            params=None if params_list is None else params_list[i], target_ratio=None if targets is None else targets[i]
        )
        ctrl.reset()
        done = False
        while not done:
            o, r, done, info = env.step(ctrl.act(o))
        out.append(info)
    return out


def summarize(res):
    err = np.array([r["err"] for r in res])
    ab = np.array([r["abort"] for r in res])
    e = np.abs(err[~ab])
    return dict(
        n=len(res),
        success=float(np.mean([r["ok"] for r in res])),
        mae_mm=float(np.mean(e)) if len(e) else np.nan,
        p90_mm=float(np.percentile(e, 90)) if len(e) else np.nan,
        bias_mm=float(np.nanmean(err)),
        abort=float(ab.mean()),
        t=float(np.mean([r["t"] for r in res])),
        Fmax=float(np.mean([r["Fmax"] for r in res])),
    )
