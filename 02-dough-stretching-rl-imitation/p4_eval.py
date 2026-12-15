import numpy as np, json
from ctrl import *
from rod import sample_batch

out = []
for drift in [0.5, 1.0, 2.0]:
    p = sample_batch(np.random.default_rng(42), 500, drift)
    sb_prior = 2.1e4
    pols = {f"fixed {r*100:.0f} cm/s": fixed(r) for r in [0.03, 0.04, 0.06, 0.08]}
    pols.update({f"stress loop, prior x{f}": stress_reg(lambda st, f=f: f * sb_prior, k=1e-5) for f in [0.6, 0.7, 0.8]})
    pols.update(
        {
            f"stress loop, online E-ID x{f}": stress_reg(lambda st, f=f: f * 0.5 * identify_E(st), k=1e-5, probe_T=0.3)
            for f in [0.8, 0.9]
        }
    )
    for name, pol in pols.items():
        o = run(p, pol)
        out.append(dict(drift=drift, policy=name, success=float(o["success"]), torn=float(o["torn"]), t=float(o["t"])))
        print(out[-1], flush=True)
json.dump(out, open("p4_results.json", "w"))
