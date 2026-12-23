"""Gradient of the wound dough with respect to the gripper actions, by reverse mode through the simulator.

    python gradient.py --decisions 1 2          # RTX 5070 Ti laptop; about 20 s per decision and gradient

The simulator overwrites its state in place, which a tape cannot undo, so make_kernels() derives a variant of the kernels
in mpm.py that writes each substep into new arrays. One decision of 0.2 s is about 3600 substeps, far too many to keep:
only the state at the start of every segment of 60 substeps is stored, and the segment is recomputed on a tape when its
adjoint is needed. Checked against central differences.
"""
import argparse
import importlib.util
import json
import math
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import warp as wp

import dough
import mpm
import strands as S

STATE = ("x", "v", "C", "J", "E", "ep")

EXTRA_KERNELS = '''
@wp.kernel
def k_hold(gm: wp.array4d(dtype=float), gv: wp.array4d(dtype=wp.vec3), gvo: wp.array4d(dtype=wp.vec3),
           act: wp.array2d(dtype=float), c0: wp.array2d(dtype=wp.vec3), t: float, hz: float, band: float, r_env: float,
           lo: wp.vec3, dx: float, nf: int):
    """Both grippers as grid velocities. act = half turn rate [rad/s], closing speed of each gripper, lifting speed."""
    g, i, j, k = wp.tid()
    old = gv[g, i, j, k]
    new = old
    if gm[g, i, j, k] > 0.0:
        b = g / nf
        xw = lo + wp.vec3(float(i), float(j), float(k)) * dx
        q = 0
        s = -1.0
        if wp.abs(xw[2] - c0[b, 1][2]) < wp.abs(xw[2] - c0[b, 0][2]):
            q = 1
            s = 1.0
        vc = wp.vec3(act[b, 2], 0.0, -s * act[b, 1])
        r = xw - (c0[b, q] + vc * t)
        d = wp.abs(r[2]) - hz
        if d < band and r[0] * r[0] + r[1] * r[1] < r_env * r_env:
            w = 1.0
            if d > 0.0:
                w = 1.0 - d / band
            new = w * (vc + wp.cross(wp.vec3(0.0, 0.0, s * act[b, 0]), r)) + (1.0 - w) * old
    gvo[g, i, j, k] = new


@wp.kernel
def k_strands(gm: wp.array4d(dtype=float), gv: wp.array4d(dtype=wp.vec3), gvo: wp.array4d(dtype=wp.vec3),
              mu_env: wp.array(dtype=float), adh_env: wp.array(dtype=float), dx: float, dt: float, nx: int, ny: int, nz: int):
    """mpm.k_field_contact with a single exit, so that every node is written exactly once."""
    b, i, j, k = wp.tid()
    g0 = 2 * b
    g1 = 2 * b + 1
    v0 = gv[g0, i, j, k]
    v1 = gv[g1, i, j, k]
    r0 = v0
    r1 = v1
    if i >= 1 and j >= 1 and k >= 1 and i <= nx - 2 and j <= ny - 2 and k <= nz - 2:
        m0 = gm[g0, i, j, k]
        m1 = gm[g1, i, j, k]
        if m0 > 1.0e-9 and m1 > 1.0e-9:
            d0 = wp.vec3(gm[g0, i + 1, j, k] - gm[g0, i - 1, j, k], gm[g0, i, j + 1, k] - gm[g0, i, j - 1, k], gm[g0, i, j, k + 1] - gm[g0, i, j, k - 1])
            d1 = wp.vec3(gm[g1, i + 1, j, k] - gm[g1, i - 1, j, k], gm[g1, i, j + 1, k] - gm[g1, i, j - 1, k], gm[g1, i, j, k + 1] - gm[g1, i, j, k - 1])
            nn = d1 - d0
            ln = wp.length(nn)
            if ln >= 1.0e-10:
                n = nn / ln
                vcm = (m0 * v0 + m1 * v1) / (m0 + m1)
                d = v0 - vcm
                dn = wp.dot(d, n)
                if dn <= 0.0:
                    if adh_env[b] > 0.0 and dn < 0.0:
                        f = wp.min(1.0, adh_env[b] * dx * dx * dt / (m0 * wp.max(-dn, 1.0e-6)))
                        e = d - f * dn * n
                        r0 = vcm + e
                        r1 = vcm - (m0 / m1) * e
                else:
                    s = d - dn * n
                    ls = wp.length(s)
                    if ls > 1.0e-7:
                        s = s * wp.max(0.0, 1.0 - mu_env[b] * dn / ls)
                    r0 = vcm + s
                    r1 = vcm - (m0 / m1) * s
    gvo[g0, i, j, k] = r0
    gvo[g1, i, j, k] = r1
'''


def make_kernels():
    """Module with the out-of-place kernels, derived from the source of mpm.py. Three singular points are guarded: the
    square root and the arc cosine in the largest eigenvalue, and nodes with almost no mass (the adjoint divides by mass
    squared). Side effect: a temporary file."""
    source = Path(mpm.__file__).read_text(encoding="utf-8")

    def kernel(name):
        i = source.index(f"@wp.kernel\ndef {name}(")
        return source[i:source.index("\n\n\n", i)]

    def swap(text, *pairs):
        for a, b in pairs:
            if text.count(a) != 1:
                raise ValueError(f"mpm.py changed: {a!r} found {text.count(a)} times")
            text = text.replace(a, b)
        return text
    vec_out = "gv: wp.array4d(dtype=wp.vec3), gvo: wp.array4d(dtype=wp.vec3),"
    head = swap(source[:source.index("@wp.kernel\ndef k_p2g(")],
                ("p = wp.sqrt(p2 / 6.0)", "p = wp.sqrt(p2 / 6.0 + 1.0e-20)"), ("if p > 1.0e-12:", "if p2 > 1.0e-14:"),
                ("* 0.5, -1.0, 1.0)", "* 0.5, -0.999999, 0.999999)"))
    p2g = swap(kernel("k_p2g"),
               ("lo: wp.vec3, inv_dx", "Jo: wp.array(dtype=float), Eo: wp.array2d(dtype=wp.mat33), epo: wp.array(dtype=float), lo: wp.vec3, inv_dx"),
               ("    Jv[p] = J\n", "    Jo[p] = J\n"), ("    E[p, 0] = e\n", "    Eo[p, 0] = e\n"), ("    E[p, nb] = Ep\n", "    Eo[p, nb] = Ep\n"),
               ("            E[p, bb] = eb\n", "            Eo[p, bb] = eb\n"), ("    ep[p] = epn\n", "    epo[p] = epn\n"), ("range(1, nb)", "range(1, NB)"))
    grid = swap(kernel("k_grid"), ("gv: wp.array4d(dtype=wp.vec3),", vec_out), ("range(ntool)", "range(1)"),
                ("if m <= 0.0:", "if m <= 1.0e-9:"), ("if lt > 1.0e-12:", "if lt > 1.0e-7:"))
    grid = re.sub(r"gv\[g, i, j, k\] = v\s*$", "gvo[g, i, j, k] = v", grid)
    g2p = swap(kernel("k_g2p"),
               ("lo: wp.vec3, hi", "xo: wp.array(dtype=wp.vec3), vo: wp.array(dtype=wp.vec3), Co: wp.array(dtype=wp.mat33), lo: wp.vec3, hi"),
               ("    v[p] = nv\n", "    vo[p] = nv\n"), ("    C[p] = nC\n", "    Co[p] = nC\n"), ("range(ntool * proj)", "range(0)"))
    g2p = re.sub(r"\n    x\[p\] = xn\s*$", "\n    xo[p] = xn", g2p)
    i = source.index("@wp.func\ndef tool_sdf(")
    parts = [head, p2g, source[i:source.index("\n\n\n", i)], grid, g2p, EXTRA_KERNELS]
    path = Path(tempfile.gettempdir()) / "mpm_out_of_place.py"
    path.write_text("\n\n\n".join(parts), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("mpm_out_of_place", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Rollout:
    """Winds the dough of `sim` with actions (K, 3) = half relative turn rate [rad/s], closing speed of each gripper [m/s],
    lifting speed [m/s], constant over one decision. One environment, one bench."""

    def __init__(self, sim, segment=60, decision=0.2):
        self.sim, self.M, self.k = sim, segment, make_kernels()
        self.segments = max(1, round(decision / sim.dt / segment))
        self.T = self.segments * segment * sim.dt
        self.nodes = (sim.B * sim.nf, *sim.n_cells.tolist())
        n, nodes = sim.n, self.nodes
        new = lambda shape, t: wp.zeros(shape, dtype=t, device=sim.dev, requires_grad=True)
        kinds = dict(x=(n, wp.vec3), v=(n, wp.vec3), C=(n, wp.mat33), J=(n, float), E=((n, sim.nb + 1), wp.mat33), ep=(n, float))
        self.a = {k: [new(*kinds[k]) for _ in range(segment + 1)] for k in STATE}
        self.gm = [new(nodes, float) for _ in range(segment)]
        self.gv = [[new(nodes, wp.vec3) for _ in range(segment)] for _ in range(4)]
        self.act, self.c0 = new((sim.B, 3), float), new((sim.B, 2), wp.vec3)
        self.unused = [new((sim.B, sim.T), wp.vec3) for _ in range(2)]                # tool impulses

    def _segment(self, t0):
        s, K, a = self.sim, self.k, self.a
        nx, ny, nz = s.n_cells.tolist()
        lo, hi, g = wp.vec3(*s.lo.tolist()), wp.vec3(*s.hi.tolist()), wp.vec3(*(s.gdir * s.gz).tolist())
        run = lambda kernel, dim, inputs: wp.launch(kernel, dim=dim, inputs=inputs, device=s.dev)
        tools = [s.ttype, s.tprm]
        for t in range(self.M):
            gm, gv = self.gm[t], [v[t] for v in self.gv]
            run(K.k_p2g, s.n, [a["x"][t], a["v"][t], a["C"][t], s.gid, s.mid, s.active, s.vol, a["J"][t], a["E"][t], a["ep"][t], s.strength,
                               s.MAT, gm, gv[0], a["J"][t + 1], a["E"][t + 1], a["ep"][t + 1], lo, 1.0 / s.dx, s.dt, s.ms, s.nb])
            run(K.k_grid, self.nodes, [gm, gv[0], gv[1], *tools, s.tmu, s.tadh, s.tpos, s.tq, s.tvel, s.tom, *self.unused, s.T, lo, s.dx,
                                       s.dt, g, nx, ny, nz, s.coff, s.nf])
            run(K.k_hold, self.nodes, [gm, gv[1], gv[2], self.act, self.c0, float(t0 + t * s.dt), S.JAW / 2, s.pad, S.R_GRIP, lo, s.dx, s.nf])
            run(K.k_strands, (s.B, nx, ny, nz), [gm, gv[2], gv[3], s.mu_field, s.adh_field, s.dx, s.dt, nx, ny, nz])
            run(K.k_g2p, s.n, [a["x"][t], a["v"][t], a["C"][t], s.env, s.gid, s.active, gv[3], *tools, s.tpos, s.tq, s.tvel, s.tom, s.T, s.mid,
                               s.vol, s.MAT, s.ms, *self.unused, s.proj, a["x"][t + 1], a["v"][t + 1], a["C"][t + 1], lo, hi, 1.0 / s.dx, s.dt])

    def _start(self, state):
        for k in STATE:
            wp.copy(self.a[k][0], state[k])
        for g in [*self.gm, *(q for v in self.gv for q in v)]:
            g.zero_()

    def _set(self, action, centres):
        self.act.assign(np.asarray(action, np.float32)[None])
        self.c0.assign(np.asarray(centres, np.float32)[None])

    def move(self, centres, a):
        """Gripper centres (2, 3) after one decision."""
        return centres + self.T * np.array([[a[2], 0, a[1]], [a[2], 0, -a[1]]])

    def forward(self, state, centres, actions, keep=False):
        """Final state, and with keep the state at the start of every segment."""
        starts = []
        for a in actions:
            self._set(a, centres)
            for q in range(self.segments):
                if keep:
                    starts.append(state)
                self._start(state)
                self._segment(q * self.M * self.sim.dt)
                state = {k: wp.clone(self.a[k][self.M], requires_grad=False) for k in STATE}
            centres = self.move(centres, a)
        return state, starts

    def gradient(self, state, centres, actions, dloss_dx):
        """Gradient (K, 3) of a loss that is linear in the final positions with weights dloss_dx (n, 3)."""
        end, starts = self.forward(state, centres, actions, keep=True)
        path = [centres]
        for a in actions:
            path.append(self.move(path[-1], a))
        adjoint = {k: wp.zeros_like(end[k], requires_grad=False) for k in STATE}
        adjoint["x"].assign(dloss_dx.astype(np.float32))
        d_centres, out = np.zeros((2, 3)), np.zeros((len(actions), 3))
        for k in reversed(range(len(actions))):
            out[k, 2] += self.T * (d_centres[0, 0] + d_centres[1, 0])              # through the start of later decisions
            out[k, 1] += self.T * (d_centres[0, 2] - d_centres[1, 2])
            self._set(actions[k], path[k])
            for q in reversed(range(self.segments)):
                self._start(starts[k * self.segments + q])
                with wp.Tape() as tape:
                    self._segment(q * self.M * self.sim.dt)
                for p in (self.act, self.c0, *(self.a[s][0] for s in STATE)):
                    p.grad.zero_()
                tape.backward(grads={self.a[s][self.M]: adjoint[s] for s in STATE})
                adjoint = {s: wp.clone(self.a[s][0].grad, requires_grad=False) for s in STATE}
                out[k] += self.act.grad.numpy()[0]
                d_centres += self.c0.grad.numpy()[0]
                tape.zero()
        return out


def pair(device, dx, turns, mass_scale=1.0):
    """One nominal pair, gripped, lifted and wound by `turns`: the simulator and the strand ids."""
    P = dough.nominal()
    dt = mpm.stable_dt(dough.vary(P, s_G=2.0), dx, mass_scale, cfl=0.3)
    sim = S.GrippedMPM(1, (-0.030, -0.042, -0.012), (0.036, 0.042, S.LENGTH + 0.015), dx, P[None],
                       [dict(type=mpm.BOX, prm=(0.01, 0.06, 0.25), mu=0.2, adh=0.0)], dt, ms=mass_scale, nf=2, mu_field=0.3, adh_field=1000.0, device=device)
    x, strand = S.lying_pair(dx / 2)
    zero = np.zeros(len(x), int)
    sim.set_particles(x, zero, zero, np.full(len(x), (dx / 2) ** 3), fid=strand)
    sim.gdir = np.array([-1.0, 0.0, 0.0])
    sim.set_tools(pos=[[[S.BENCH_X - 0.01, 0.0, 0.12]]], quat=[[[0, 0, 0, 1]]])
    sim.setup_grips(max(2, round(0.009 / dx)) * dx)
    sim.grip([[S.Z_LEFT, S.Z_LEFT + 0.152]])
    zero, w = np.zeros((1, 2)), 2 * math.pi
    sim.advance(0.1)
    sim.move_grips(zero, zero, zero + 0.008 / 0.15)
    sim.advance(0.15)
    if turns:
        sim.move_grips([[-w, w]], [[0.005, -0.005]], zero)
        sim.advance(turns / 2)
    return sim, strand


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--start", type=float, default=0.6, help="turns wound before the first decision")
    ap.add_argument("--change", type=float, default=0.05, help="relative step of the central differences")
    ap.add_argument("--dx", type=float, default=0.003)
    ap.add_argument("--mass-scale", type=float, default=1.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=Path("runs/gradient.json"))
    a = ap.parse_args()
    wp.config.quiet = True
    sim, strand = pair(a.device, a.dx, a.start, a.mass_scale)
    roll = Rollout(sim)
    state, centres = {k: wp.clone(getattr(sim, k), requires_grad=False) for k in STATE}, sim.g_pos.numpy()[0].astype(float)
    # loss: sideways distance between the strands, plus their height, in a window half way between the grippers
    x = sim.x.numpy()
    w = np.exp(-((x[:, 2] - centres[:, 2].mean()) / 0.02) ** 2)
    w *= 1e3 / w.sum()
    weight = np.stack([0.3 * w, w * np.where(strand == 1, 1.0, -1.0), 0 * w], 1)
    loss = lambda actions: float((weight * roll.forward(state, centres, actions)[0]["x"].numpy().astype(float)).sum())
    results = []
    for K in a.decisions:
        actions = np.tile([2 * math.pi, 0.005, 0.005], (K, 1))
        start = time.time()
        g = roll.gradient(state, centres, actions, weight)
        seconds, diff = time.time() - start, np.zeros((K, 3))
        for i in np.ndindex(K, 3):
            step = np.zeros((K, 3))
            step[i] = a.change * actions[i]
            diff[i] = (loss(actions + step) - loss(actions - step)) / (2 * step[i])
        results.append(dict(decisions=K, substeps=K * roll.segments * roll.M, seconds=seconds, reverse_mode=g.tolist(), central_difference=diff.tolist()))
        print(f"{K} decision(s), {results[-1]['substeps']} substeps, {seconds:.0f} s\n  columns: turn rate, closing speed, lifting speed"
              f"\n  reverse mode        {np.array2string(g, precision=4)}\n  central difference  {np.array2string(diff, precision=4)}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    info = dict(dx=a.dx, mass_scale=a.mass_scale, start_turns=a.start, change=a.change, warp=wp.__version__)
    a.out.write_text(json.dumps(dict(run=info, results=results), indent=1))


if __name__ == "__main__":
    main()
