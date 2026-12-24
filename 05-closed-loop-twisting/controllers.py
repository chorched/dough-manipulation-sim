"""Four controllers with the same observations and actions. Each is called as f(obs, memory, **parameters) -> action (B, 3);
memory is a dict that lives for one episode. The defaults are the settings of the reported runs."""
from pathlib import Path

import numpy as np

DT, STEPS = 0.2, 12
FEATURES = ("turns", "width", "top", "low", "side", "length", "cmd", "lift")
MODEL_FILE = Path(__file__).with_name("springback.npz")
_model = {}


def _action(o, rate, feed, lift):
    return np.stack([rate, np.full_like(rate, feed), np.clip((lift - o["lift"]) / DT, -0.03, 0.03)], 1)


def fixed(o, mem, turns=3.52, rate=2.0, feed=0.22, lift=0.004, slow=0.75):
    """Fixed program: turn the grippers by `turns`, slower in the second half. No camera."""
    r = np.clip((turns - o["cmd"]) / DT, 0, np.where(o["cmd"] > turns / 2, rate * slow, rate))
    return _action(o, r, feed, lift)


def one_look(o, mem, turns=3.08, rate=2.0, feed=0.22, lift=0.004, slow=0.75, look=5):
    """Fixed program with one image at decision `look`: it shows which share of the gripper turn reached the dough, and the
    total is corrected once."""
    k = int(round(o["step"][0] * STEPS))
    if k == 0:
        mem["goal"] = np.full_like(o["cmd"], turns)
    if k == look:
        mem["goal"] = turns / np.clip(o["turns"] / np.maximum(o["cmd"], 1e-6), 0.6, 1.0)
    r = np.clip((mem["goal"] - o["cmd"]) / DT, 0, np.where(o["cmd"] > mem["goal"] / 2, rate * slow, rate))
    return _action(o, r, feed, lift)


def feedback(o, mem, turns=3.05, rate=1.97, feed=0.365, lift=0.003, slow=0.92):
    """5 Hz feedback: turn until the camera counts `turns`."""
    r = np.clip((turns - o["turns"]) / DT, 0, np.where(o["turns"] > turns / 2, rate * slow, rate))
    return _action(o, r, feed, lift)


def quadratic(X, mean, std):
    """1, x_i and x_i x_j of the scaled observations X (n, 8)."""
    Z = (X - mean) / std
    i, j = np.triu_indices(Z.shape[1])
    return np.c_[np.ones(len(Z)), Z, Z[:, i] * Z[:, j]]


def springback_model():
    """Coefficients of the ridge regression, read once."""
    if not _model:
        _model.update(np.load(MODEL_FILE))
    return _model


def feedback_predict(o, mem, target=2.90, rate=1.97, feed=0.365, lift=0.003, slow=0.92, look=2.0):
    """5 Hz feedback with springback prediction. When the camera counts `look` turns, a ridge regression on camera and
    encoder values predicts how far this piece will unwind after release; goal = target + prediction. The last part is
    spread over two decisions so that the command delay does not cause overshoot."""
    model = springback_model()
    goal = mem.setdefault("goal", np.full_like(o["turns"], np.nan))
    new = np.isnan(goal) & (o["turns"] >= look)
    if new.any():
        F = quadratic(np.stack([o[k] for k in FEATURES], 1), model["mean"], model["std"])
        goal[new] = target + np.clip(F @ model["weights"], 0.1, 0.8)[new]
    coming = 0.05 * 0.9 * o["act"][:, 0]                         # turns still to come from the delayed last command
    left = np.where(np.isnan(goal), 3.0, goal) - o["turns"] - coming
    full = np.where(o["turns"] > 1.5, rate * slow, rate)
    r = np.where(left > 1.7 * full * DT, full, np.clip(left / (1.6 * DT), 0, full))
    return _action(o, r, feed, lift)


ALL = dict(fixed=fixed, one_look=one_look, feedback=feedback, feedback_predict=feedback_predict)
