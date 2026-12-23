"""Two dough strands held by two grippers: geometry, idealised grips on top of the MPM, and shape measurements.

The strands lie side by side along z on a bench; gravity acts along -x. A grip is an idealised conforming clamp: the
dough within JAW/2 of its centre moves rigidly with the gripper, and a pad of a few cells blends to the free dough.
There is no contact model between finger and dough, so getting the dough out of the gripper is not covered.
"""
import math

import numpy as np
import warp as wp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import mpm

LENGTH = 0.260                       # strand length [m]
RADIUS = 0.007                       # strand radius
GAP = 0.001                          # gap between the strands at rest
R_HELIX = RADIUS + GAP / 2           # distance of each strand from the common axis
JAW = 0.012                          # gripped length
R_GRIP = 0.022                       # radius of the region a gripper holds
Z_LEFT = 0.046                       # position of the left gripper
BENCH_X = -(2 * RADIUS + GAP / 2 + 0.001)

TARGET, TOLERANCE = 2.8, 0.15        # turns wanted after release
SEAM_WINDOW, SEAM_MIN = 0.015, 0.5   # no 15 mm window may carry less than half of the mean twist


# ---------------------------------------------------------------- geometry and measurements (pure functions)
def lying_pair(h):
    """Particles with spacing h of both strands, and the strand id of each."""
    along, across = np.arange(h / 2, LENGTH, h), np.arange(-RADIUS + h / 2, RADIUS, h)
    p = np.stack(np.meshgrid(across, across, along, indexing="ij"), -1).reshape(-1, 3)
    p = p[p[:, 0] ** 2 + p[:, 1] ** 2 <= RADIUS ** 2]
    x = np.concatenate([p + [0, -R_HELIX, 0], p + [0, R_HELIX, 0]])
    return x, np.repeat([0, 1], len(p))


def closing_speed(turns, rate, l_free):
    """Speed at which two grippers must approach so that inextensible strands keep their length while they wind up."""
    theta, omega = 2 * math.pi * turns, 2 * math.pi * rate
    free = l_free + (R_HELIX * theta) ** 2 / (2 * max(l_free, 0.02))
    end = math.sqrt(max(free ** 2 - (R_HELIX * theta) ** 2, 0.0))
    return R_HELIX ** 2 * theta * omega / end if end > 1e-4 else 0.0


def twist_turns(p, strand, z_lo, z_hi, n=12):
    """Turns of one strand around the other between z_lo and z_hi, from the strand centroids of thin slices."""
    n = max(n, int((z_hi - z_lo) / 0.003) + 1)                      # wider steps would miss turns in a tight twist
    angle = []
    for z in np.linspace(z_lo, z_hi, n):
        s = np.abs(p[:, 2] - z) < 0.002
        a, b = s & (strand == 0), s & (strand == 1)
        if a.sum() < 5 or b.sum() < 5:
            return float("nan")
        d = p[b].mean(0) - p[a].mean(0)
        angle.append(math.atan2(d[1], d[0]))
    u = np.unwrap(angle)
    return float((u[-1] - u[0]) / (2 * math.pi))


def connected_share(p, h):
    """Share of a strand's particles in its largest piece; below 0.98 the strand has torn."""
    pairs = cKDTree(p).query_pairs(1.8 * h, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(p), len(p)))
    return float(np.bincount(connected_components(graph, directed=False)[1]).max() / len(p))


def slices(p, z_lo, z_hi, n0, dz=0.006):
    """Area relative to rest (n0 particles per slice) and distance of the centroid from the axis, per slice."""
    edges = np.arange(z_lo, z_hi + 1e-9, dz)
    area, offset = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (p[:, 2] >= a) & (p[:, 2] < b)
        area.append(s.sum() / n0)
        offset.append(np.hypot(*p[s, :2].mean(0)) if s.any() else 0.0)
    return np.array(area), np.array(offset)


def measure(p, strand, z_lo, z_hi, n0, h):
    """Everything the seven criteria need, for the twist between z_lo and z_hi after release."""
    area, offset, spread = [], [], []
    for s in (0, 1):
        a, o = slices(p[strand == s], z_lo, z_hi, n0)
        d = np.sqrt(a)
        area.append(a.min())
        offset.append(o.max())
        spread.append(d.std() / max(d.mean(), 1e-9))
    turns = twist_turns(p, strand, z_lo, z_hi)
    cut = np.linspace(z_lo, z_hi, 4)
    windows = np.arange(z_lo, z_hi - SEAM_WINDOW + 1e-9, 0.003)
    loosest = min(twist_turns(p, strand, z, z + SEAM_WINDOW, n=6) / SEAM_WINDOW for z in windows)
    return dict(turns=turns, min_area=float(min(area)), cv=float(max(spread)), dev=float(max(offset) / R_HELIX),
                conn=min(connected_share(p[strand == s], h) for s in (0, 1)),
                thirds=[twist_turns(p, strand, a, b, n=8) for a, b in zip(cut[:-1], cut[1:])],
                seam=float(loosest / (turns / (z_hi - z_lo))))


def judge(m, lost):
    """The seven criteria. A piece counts as a success only if all hold."""
    thirds = np.array(m["thirds"])
    return dict(intact=m["conn"] >= 0.98 and m["min_area"] >= 0.3,           # no tear, no strong necking
                no_arch=m["dev"] <= 2.5,                                     # stays on the axis
                even_diameter=m["cv"] <= 0.15,
                even_pitch=bool(np.all(np.abs(thirds / thirds.mean() - 1) <= 0.4)),
                no_pass=abs(lost) < 0.3,                                     # the strands did not pass through each other
                seam=m["seam"] >= SEAM_MIN,
                total=abs(m["turns"] - TARGET) <= TOLERANCE)


# ---------------------------------------------------------------- grips on the grid and on the particles
@wp.func
def rotate_z(a: float, r: wp.vec3):
    c = wp.cos(a)
    s = wp.sin(a)
    return wp.vec3(c * r[0] - s * r[1], s * r[0] + c * r[1], r[2])


@wp.kernel
def k_grip_grid(gm: wp.array4d(dtype=float), gv: wp.array4d(dtype=wp.vec3), om: wp.array2d(dtype=float),
                c: wp.array2d(dtype=wp.vec3), vc: wp.array2d(dtype=wp.vec3), closed: wp.array2d(dtype=int),
                r_env: float, hz: float, band: float, lo: wp.vec3, dx: float, nf: int):
    """Grid nodes inside the nearest closed gripper follow it; the pad of width `band` blends to the free velocity."""
    g, i, j, k = wp.tid()
    if gm[g, i, j, k] <= 0.0:
        return
    b = g / nf
    xw = lo + wp.vec3(float(i), float(j), float(k)) * dx
    best = int(-1)
    bd = float(1.0e9)
    for q in range(2):
        if closed[b, q] == 0:
            continue
        r = xw - c[b, q]
        d = wp.abs(r[2]) - hz
        if d < bd and r[0] * r[0] + r[1] * r[1] < r_env * r_env:
            bd = d
            best = q
    if best < 0 or bd >= band:
        return
    w = float(1.0)
    if bd > 0.0:
        w = 1.0 - bd / band
    vr = vc[b, best] + wp.cross(wp.vec3(0.0, 0.0, om[b, best]), xw - c[b, best])
    gv[g, i, j, k] = w * vr + (1.0 - w) * gv[g, i, j, k]


@wp.kernel
def k_grip_move(th: wp.array2d(dtype=float), om: wp.array2d(dtype=float), c: wp.array2d(dtype=wp.vec3),
                vc: wp.array2d(dtype=wp.vec3), dt: float):
    b, q = wp.tid()
    th[b, q] = th[b, q] + dt * om[b, q]
    c[b, q] = c[b, q] + dt * vc[b, q]


@wp.kernel
def k_grip_particles(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33),
                     env: wp.array(dtype=int), held: wp.array(dtype=int), xref: wp.array(dtype=wp.vec3),
                     th: wp.array2d(dtype=float), om: wp.array2d(dtype=float), c: wp.array2d(dtype=wp.vec3),
                     vc: wp.array2d(dtype=wp.vec3)):
    p = wp.tid()
    q = held[p]
    if q < 0:
        return
    b = env[p]
    w = om[b, q]
    r = rotate_z(th[b, q], xref[p])
    x[p] = c[b, q] + r
    v[p] = vc[b, q] + wp.cross(wp.vec3(0.0, 0.0, w), r)
    C[p] = wp.mat33(0.0, -w, 0.0, w, 0.0, 0.0, 0.0, 0.0, 0.0)


class GrippedMPM(mpm.MPM):
    """MPM with a left (0) and a right (1) gripper in every environment."""

    def setup_grips(self, pad):
        shape, d = (self.B, 2), self.dev
        self.pad = pad
        self.held = wp.array(np.full(self.n, -1, np.int32), dtype=int, device=d)
        self.xref = wp.zeros(self.n, dtype=wp.vec3, device=d)
        self.g_angle, self.g_omega = (wp.zeros(shape, dtype=float, device=d) for _ in range(2))
        self.g_pos, self.g_vel = (wp.zeros(shape, dtype=wp.vec3, device=d) for _ in range(2))
        self.closed = wp.zeros(shape, dtype=int, device=d)

    def grip(self, z):
        """Close both grippers at the axial positions z (B, 2) on whatever dough lies there."""
        x, z = self.x.numpy(), np.asarray(z, float)
        held, ref = np.full(self.n, -1, np.int32), np.zeros((self.n, 3), np.float32)
        for q in range(2):
            dz = x[:, 2] - z[self.env_np, q]
            s = (np.abs(dz) < JAW / 2) & (np.hypot(x[:, 0], x[:, 1]) < R_GRIP)
            held[s] = q
            ref[s] = np.c_[x[s, :2], dz[s]]
        pos = np.zeros((self.B, 2, 3), np.float32)
        pos[..., 2] = z
        self.held.assign(held)
        self.xref.assign(ref)
        self.g_pos.assign(pos)
        self.closed.fill_(1)
        for a in (self.g_angle, self.g_omega, self.g_vel):
            a.zero_()

    def release(self):
        self.held.fill_(-1)
        for a in (self.closed, self.g_omega, self.g_vel):
            a.zero_()

    def move_grips(self, omega, v_axial, v_lift):
        """Turn rate [rad/s], axial and lifting speed [m/s] of each gripper, all (B, 2)."""
        v = np.zeros((self.B, 2, 3), np.float32)
        v[..., 2], v[..., 0] = v_axial, v_lift
        self.g_omega.assign(np.asarray(omega, np.float32))
        self.g_vel.assign(v)

    def _grid_hook(self):
        wp.launch(k_grip_grid, dim=self.gm.shape, device=self.dev,
                  inputs=[self.gm, self.gv, self.g_omega, self.g_pos, self.g_vel, self.closed, R_GRIP, JAW / 2, self.pad,
                          wp.vec3(*self.lo.tolist()), self.dx, self.nf])

    def substep(self):
        super().substep()
        wp.launch(k_grip_move, dim=(self.B, 2), device=self.dev,
                  inputs=[self.g_angle, self.g_omega, self.g_pos, self.g_vel, self.dt])
        wp.launch(k_grip_particles, dim=self.n, device=self.dev,
                  inputs=[self.x, self.v, self.C, self.env, self.held, self.xref, self.g_angle, self.g_omega,
                          self.g_pos, self.g_vel])
