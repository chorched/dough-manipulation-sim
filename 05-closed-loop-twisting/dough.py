"""Dough material: nominal parameters fitted to published rheology data, and piece-to-piece variation."""
import json
from pathlib import Path

import numpy as np

from layout import NBR, NPAR, P_EC, P_G, P_G0, P_HY, P_MD, P_SY0

FIT_FILE = Path(__file__).with_name("dough_fit.json")


def nominal():
    """Fitted parameter vector (NPAR,) in the order of layout.py."""
    p = np.asarray(json.loads(FIT_FILE.read_text())["P"], float)
    return np.concatenate([p, np.zeros(NPAR - len(p))])


def vary(P, s_G=1.0, s_y=1.0, s_h=1.0, s_e=1.0, d_md=0.0):
    """Parameter vector of one piece. s_G scales every modulus and the yield stress, s_y the yield stress alone,
    s_h the hardening exponent, s_e the strain at which the network relaxes; d_md shifts the rate exponent."""
    P = np.array(P, float)
    P[P_G0] *= s_G
    P[P_G:P_G + NBR] *= s_G
    P[P_SY0] *= s_G * s_y
    P[P_HY] *= s_h
    P[P_EC] *= s_e
    P[P_MD] = max(0.3, P[P_MD] + d_md)
    return P
