import numpy as np, json, itertools
from multiprocessing import Pool

N = 40


def job(args):
    from run import episode, Scene

    kind, mode, val, seed = args
    rng = np.random.default_rng(seed)
    sc = Scene()
    out = []
    for k in range(N):
        kw = dict(latency=0.1, speed_err=0.25)
        if kind == "latency":
            kw["latency"] = val
        elif kind == "speed":
            kw["speed_err"] = val
        elif kind == "nocalib":
            kw["calib_err"] = False
        r = episode(mode, rng, scene=sc, **kw)
        out.append(
            {
                k2: (float(v) if isinstance(v, (np.floating, float, int)) and not isinstance(v, bool) else v)
                for k2, v in r.items()
            }
        )
    return dict(kind=kind, mode=mode, val=val, res=out)


modes = ["open_loop", "ibvs", "ibvs_ff", "ibvs_ff_lat"]
jobs = [("latency", m, L, 1000 + i) for i, L in enumerate([0.0, 0.05, 0.1, 0.2, 0.3]) for m in modes]
jobs += [("speed", m, s, 2000 + i) for i, s in enumerate([0.0, 0.1, 0.25, 0.4]) for m in ["open_loop", "ibvs_ff_lat"]]
jobs += [("nocalib", m, 0, 3000) for m in modes]
if __name__ == "__main__":
    with Pool(4) as p:
        res = p.map(job, jobs)
    json.dump(res, open("results.json", "w"))
    print("done", len(res))
