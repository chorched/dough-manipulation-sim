"""Batched two-field 3-D MLS-MPM for dough, written in NVIDIA Warp.

- B independent environments, each with its own grid (array4d) and its own kinematic tools; particles carry an env id
  and a material id (rows of a material table, layout in layout.py), so every env can hold a different dough and
  several materials (e.g. dough + filling).
- Constitutive update: multi-branch visco-elasto-plasticity with damage in log strain, tensor form: each branch keeps a
  deviatoric elastic log-strain tensor e_b, updated with the corotational (Jaumann) log-strain rate
  e <- e + dt (D_dev + W e - e W), then relaxation / plastic return.
- Tools: kinematic rigid primitives (box, capsule, sphere, cylinder) with position, orientation, linear and angular
  velocity per env; grid contact with Coulomb friction and finite-strength adhesion (a separating node stays stuck
  until the needed impulse exceeds sigma_a * dx^2 * dt). The table is a static box tool. Contact impulses are
  accumulated per tool -> force readout (what a force/torque sensor at the tool would see, minus the tool's own inertia).
- Mass scaling ms (quasi-static processes): particle mass x ms, gravity / ms (weight unchanged); stable dt grows
  ~ sqrt(ms). Kinetic energy must stay small (check with kinetic_ratio()).
"""
import math

import numpy as np
import warp as wp

from layout import NBR, NPAR, P_K, P_G0, P_SY0, P_HY, P_KH, P_EC, P_MD, P_RHO, P_D0, P_D1, P_G, P_TAU, P_HA

NB = NBR + 1
BOX, CAPSULE, SPHERE, CYL, ARC = 0, 1, 2, 3, 4
SQ23 = math.sqrt(2.0 / 3.0)

CONTACT_OFF = 0.5           # contact surface pushed out by half a cell: tool forces then agree across grids


@wp.func
def qw(fx: float):
    return wp.vec3(0.5 * (1.5 - fx) * (1.5 - fx), 0.75 - (fx - 1.0) * (fx - 1.0), 0.5 * (fx - 0.5) * (fx - 0.5))


@wp.func
def dev_norm(e: wp.mat33):
    return wp.sqrt(wp.ddot(e, e) + 1.0e-30)


@wp.kernel
def k_clear(gm: wp.array4d(dtype=float), gv: wp.array4d(dtype=wp.vec3)):
    b, i, j, k = wp.tid()
    gm[b, i, j, k] = 0.0
    gv[b, i, j, k] = wp.vec3(0.0)


@wp.func
def max_eig_sym(A: wp.mat33):
    """Largest eigenvalue of a symmetric 3x3 matrix (trigonometric closed form)."""
    p1 = A[0, 1] * A[0, 1] + A[0, 2] * A[0, 2] + A[1, 2] * A[1, 2]
    q = (A[0, 0] + A[1, 1] + A[2, 2]) / 3.0
    p2 = (A[0, 0] - q) * (A[0, 0] - q) + (A[1, 1] - q) * (A[1, 1] - q) + (A[2, 2] - q) * (A[2, 2] - q) + 2.0 * p1
    p = wp.sqrt(p2 / 6.0)
    res = q
    if p > 1.0e-12:
        Bm = (A - wp.identity(n=3, dtype=float) * q) * (1.0 / p)
        r = wp.clamp(wp.determinant(Bm) * 0.5, -1.0, 1.0)
        res = q + 2.0 * p * wp.cos(wp.acos(r) / 3.0)
    return res


@wp.kernel
def k_p2g(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33),
          env: wp.array(dtype=int), mid: wp.array(dtype=int), active: wp.array(dtype=int), vol: wp.array(dtype=float),
          Jv: wp.array(dtype=float), E: wp.array2d(dtype=wp.mat33), ep: wp.array(dtype=float), strength: wp.array(dtype=float),
          MAT: wp.array2d(dtype=float), gm: wp.array4d(dtype=float), gv: wp.array4d(dtype=wp.vec3),
          lo: wp.vec3, inv_dx: float, dt: float, ms: float, nb: int):
    p = wp.tid()
    if active[p] == 0:
        return
    b = env[p]
    m = mid[p]
    L = C[p]
    D = 0.5 * (L + wp.transpose(L))
    W = 0.5 * (L - wp.transpose(L))
    trD = wp.trace(D)
    Dd = D - wp.identity(n=3, dtype=float) * (trD / 3.0)
    J = Jv[p] * wp.exp(dt * trD)
    Jv[p] = J
    kh = MAT[m, P_KH]
    s = wp.mat33(0.0)
    epn = ep[p]
    # equilibrium branch (elasto-plastic)
    e = E[p, 0]
    e = e + dt * (Dd + W @ e - e @ W)
    G0 = MAT[m, P_G0]
    n0 = dev_norm(e)
    H0 = wp.exp(kh * (2.0 / 3.0) * n0 * n0)
    Ep = E[p, nb]                                    # plastic log-strain tensor (co-rotated)
    Ep = Ep + dt * (W @ Ep - Ep @ W)
    ha = MAT[m, P_HA]
    hv = (1.0 - ha) * epn + ha * max_eig_sym(Ep)
    sy = MAT[m, P_SY0] * wp.exp(MAT[m, P_HY] * hv)
    lim = SQ23 * sy
    if 2.0 * G0 * H0 * n0 > lim:
        n = wp.min(n0, lim / (2.0 * G0 + 1.0e-30))
        for it in range(4):
            Hn = wp.exp(kh * (2.0 / 3.0) * n * n)
            f = 2.0 * G0 * Hn * n - lim
            df = 2.0 * G0 * Hn * (1.0 + 2.0 * kh * (2.0 / 3.0) * n * n)
            n = wp.max(n - f / df, 0.0)
        Ep = Ep + e * (1.0 - n / n0)
        e = e * (n / n0)
        epn = epn + SQ23 * (n0 - n)
        n0 = n
    E[p, 0] = e
    E[p, nb] = Ep
    s = s + (2.0 * G0 * wp.exp(kh * (2.0 / 3.0) * n0 * n0)) * e
    # Maxwell branches
    ec = MAT[m, P_EC]
    md = MAT[m, P_MD]
    for bb in range(1, nb):
        G = MAT[m, P_G + bb - 1]
        if G > 0.0:
            eb = E[p, bb]
            eb = eb + dt * (Dd + W @ eb - eb @ W)
            nbn = dev_norm(eb)
            if nbn > 1.0e-12:
                # backward Euler e_new = e_tr / (1 + dt r(e_new)) on the norm (Newton in y = ln n)
                kk = dt / MAT[m, P_TAU + bb - 1]
                ytr = wp.log(nbn)
                y = ytr
                for it in range(12):
                    qq = wp.pow(SQ23 * wp.exp(y) / ec, md)
                    den = 1.0 + kk * (1.0 + qq)
                    y = y - (y + wp.log(den) - ytr) / (1.0 + kk * md * qq / den)
                eb = eb * wp.exp(y - ytr)
            E[p, bb] = eb
            nbn = dev_norm(eb)
            s = s + (2.0 * G * wp.exp(kh * (2.0 / 3.0) * nbn * nbn)) * eb
    ep[p] = epn
    dmg = wp.clamp((epn - MAT[m, P_D0]) / (MAT[m, P_D1] - MAT[m, P_D0]), 0.0, 0.95)
    lnJ = wp.log(J)
    pres = MAT[m, P_K] * lnJ
    if J > 1.0:
        pres = pres * (1.0 - dmg)
    kir = (s * (1.0 - dmg) + wp.identity(n=3, dtype=float) * pres) * strength[p]
    mass = MAT[m, P_RHO] * vol[p] * ms
    affine = (-dt * vol[p] * 4.0 * inv_dx * inv_dx) * kir + mass * L
    xp = (x[p] - lo) * inv_dx
    base = wp.vec3i(int(xp[0] - 0.5), int(xp[1] - 0.5), int(xp[2] - 0.5))
    fx = xp - wp.vec3(float(base[0]), float(base[1]), float(base[2]))
    w0 = qw(fx[0]); w1 = qw(fx[1]); w2 = qw(fx[2])
    for i in range(3):
        for j in range(3):
            for k in range(3):
                dpos = (wp.vec3(float(i), float(j), float(k)) - fx) / inv_dx
                wt = w0[i] * w1[j] * w2[k]
                wp.atomic_add(gv, b, base[0] + i, base[1] + j, base[2] + k, wt * (mass * v[p] + affine @ dpos))
                wp.atomic_add(gm, b, base[0] + i, base[1] + j, base[2] + k, wt * mass)


@wp.func
def tool_sdf(typ: int, prm: wp.vec3, pos: wp.vec3, q: wp.quat, xw: wp.vec3):
    """Returns vec4(phi, nx, ny, nz) (outward normal, world frame)."""
    xl = wp.quat_rotate_inv(q, xw - pos)
    phi = float(0.0)
    nl = wp.vec3(0.0, 0.0, 1.0)
    if typ == 0:                      # box, half extents prm
        d = wp.vec3(wp.abs(xl[0]) - prm[0], wp.abs(xl[1]) - prm[1], wp.abs(xl[2]) - prm[2])
        dm = wp.vec3(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0))
        out = wp.length(dm)
        mx = wp.max(d[0], wp.max(d[1], d[2]))
        if out > 0.0:
            phi = out
            nl = wp.vec3(dm[0] * wp.sign(xl[0]), dm[1] * wp.sign(xl[1]), dm[2] * wp.sign(xl[2])) / out
        else:
            phi = mx
            if d[0] >= d[1] and d[0] >= d[2]:
                nl = wp.vec3(wp.sign(xl[0]), 0.0, 0.0)
            elif d[1] >= d[2]:
                nl = wp.vec3(0.0, wp.sign(xl[1]), 0.0)
            else:
                nl = wp.vec3(0.0, 0.0, wp.sign(xl[2]))
    elif typ == 4:                    # curved shell along local z: mid radius prm[0], half thickness prm[1], half length prm[2], +-1.35 rad about +y
        ax = wp.abs(xl[0])
        r2 = wp.sqrt(ax * ax + xl[1] * xl[1]) + 1.0e-12
        d2 = r2 - prm[0]
        n2 = wp.vec2(xl[0] / r2, xl[1] / r2)
        if wp.atan2(ax, xl[1]) > 1.35:
            ex = ax - prm[0] * 0.97572
            ey = xl[1] - prm[0] * 0.21901
            d2 = wp.sqrt(ex * ex + ey * ey) + 1.0e-12
            n2 = wp.vec2(ex * wp.sign(xl[0]) / d2, ey / d2)
        elif d2 < 0.0:
            d2 = -d2
            n2 = -n2
        d2 = d2 - prm[1]
        dz = wp.abs(xl[2]) - prm[2]
        if d2 > 0.0 and dz > 0.0:
            phi = wp.sqrt(d2 * d2 + dz * dz)
            nl = wp.vec3(n2[0] * d2 / phi, n2[1] * d2 / phi, wp.sign(xl[2]) * dz / phi)
        elif d2 >= dz:
            phi = d2
            nl = wp.vec3(n2[0], n2[1], 0.0)
        else:
            phi = dz
            nl = wp.vec3(0.0, 0.0, wp.sign(xl[2]))
    elif typ == 1:                    # capsule along local x: radius prm[0], half length prm[1]
        c = wp.clamp(xl[0], -prm[1], prm[1])
        r = xl - wp.vec3(c, 0.0, 0.0)
        lr = wp.length(r)
        phi = lr - prm[0]
        if lr > 1.0e-9:
            nl = r / lr
    elif typ == 2:                    # sphere radius prm[0]
        lr = wp.length(xl)
        phi = lr - prm[0]
        if lr > 1.0e-9:
            nl = xl / lr
    else:                             # cylinder along local x: radius prm[0], half length prm[1]
        rr = wp.sqrt(xl[1] * xl[1] + xl[2] * xl[2])
        dr = rr - prm[0]
        dx = wp.abs(xl[0]) - prm[1]
        if dr > 0.0 and dx > 0.0:
            phi = wp.sqrt(dr * dr + dx * dx)
            nl = wp.normalize(wp.vec3(dx * wp.sign(xl[0]), dr * xl[1] / rr, dr * xl[2] / rr))
        elif dr > dx:
            phi = dr
            if rr > 1.0e-9:
                nl = wp.vec3(0.0, xl[1] / rr, xl[2] / rr)
        else:
            phi = dx
            nl = wp.vec3(wp.sign(xl[0]), 0.0, 0.0)
    n = wp.quat_rotate(q, nl)
    return wp.vec4(phi, n[0], n[1], n[2])


@wp.kernel
def k_grid(gm: wp.array4d(dtype=float), gv: wp.array4d(dtype=wp.vec3),
           ttype: wp.array(dtype=int), tprm: wp.array(dtype=wp.vec3), tmu: wp.array2d(dtype=float), tadh: wp.array2d(dtype=float),
           tpos: wp.array2d(dtype=wp.vec3), tq: wp.array2d(dtype=wp.quat), tvel: wp.array2d(dtype=wp.vec3),
           tom: wp.array2d(dtype=wp.vec3), timp: wp.array2d(dtype=wp.vec3), ttrq: wp.array2d(dtype=wp.vec3),
           ntool: int, lo: wp.vec3, dx: float, dt: float, gacc: wp.vec3, nx: int, ny: int, nz: int, coff: float, nf: int):
    g, i, j, k = wp.tid()                # grid index g = env * nf + field (multi-field MPM: one grid per field)
    b = g / nf                           # env index (tools are per env)
    m = gm[g, i, j, k]
    if m <= 0.0:
        return
    v = gv[g, i, j, k] / m + dt * gacc
    xw = lo + wp.vec3(float(i), float(j), float(k)) * dx
    for t in range(ntool):
        r = tool_sdf(ttype[t], tprm[t], tpos[b, t], tq[b, t], xw)
        r = wp.vec4(r[0] - coff, r[1], r[2], r[3])          # contact surface pushed out by coff (default 0)
        if r[0] < 0.0:
            nrm = wp.vec3(r[1], r[2], r[3])
            vt = tvel[b, t] + wp.cross(tom[b, t], xw - tpos[b, t])
            vr = v - vt
            vn = wp.dot(vr, nrm)
            vold = v
            if vn < 0.0:
                vtan = vr - vn * nrm
                lt = wp.length(vtan)
                if lt > 1.0e-12:
                    vtan = vtan * wp.max(0.0, 1.0 + tmu[b, t] * vn / lt)
                vr = vtan
            else:
                cap = tadh[b, t] * dx * dx * dt / m
                if vn <= cap:
                    vr = wp.vec3(0.0)
                else:
                    vr = vr - cap * nrm
            v = vr + vt
            imp = -m * (v - vold)               # impulse on the tool
            wp.atomic_add(timp, b, t, imp)
            wp.atomic_add(ttrq, b, t, wp.cross(xw - tpos[b, t], imp))
        elif r[0] < dx and tadh[b, t] > 0.0:
            # adhesion band one cell thick outside the surface: limits separation (sticky tool / closed gripper)
            nrm = wp.vec3(r[1], r[2], r[3])
            vt = tvel[b, t] + wp.cross(tom[b, t], xw - tpos[b, t])
            vr = v - vt
            vn = wp.dot(vr, nrm)
            if vn > 0.0:
                vold = v
                cap = tadh[b, t] * dx * dx * dt / m
                if vn <= cap:
                    vr = vr - vn * nrm
                else:
                    vr = vr - cap * nrm
                v = vr + vt
                imp = -m * (v - vold)
                wp.atomic_add(timp, b, t, imp)
                wp.atomic_add(ttrq, b, t, wp.cross(xw - tpos[b, t], imp))
    # domain walls (slip, 2 cells)
    if i < 2 and v[0] < 0.0:
        v = wp.vec3(0.0, v[1], v[2])
    if i > nx - 3 and v[0] > 0.0:
        v = wp.vec3(0.0, v[1], v[2])
    if j < 2 and v[1] < 0.0:
        v = wp.vec3(v[0], 0.0, v[2])
    if j > ny - 3 and v[1] > 0.0:
        v = wp.vec3(v[0], 0.0, v[2])
    if k < 2 and v[2] < 0.0:
        v = wp.vec3(v[0], v[1], 0.0)
    if k > nz - 3 and v[2] > 0.0:
        v = wp.vec3(v[0], v[1], 0.0)
    gv[g, i, j, k] = v


@wp.kernel
def k_field_contact(gm: wp.array4d(dtype=float), gv: wp.array4d(dtype=wp.vec3), mu_env: wp.array(dtype=float), adh_env: wp.array(dtype=float), dx: float,
                    dt: float, nx: int, ny: int, nz: int):
    """Two-field grid contact (Bardenhagen et al. 2000): where both fields of an env have mass at a node and are
    approaching along the interface normal, both get the centre-of-mass normal velocity; the tangential relative velocity
    is reduced by Coulomb friction mu. Separating fields are held together only up to an adhesion (tack) stress adh [Pa]
    (impulse adh * dx^2 * dt per node and step), so the strands stick lightly but never merge into one body.
    Normal n = normalize(grad m1 - grad m0) points from field 0 into field 1. Launch dim (B, nx, ny, nz), nf = 2."""
    b, i, j, k = wp.tid()
    mu = mu_env[b]
    adh = adh_env[b]
    if i < 1 or j < 1 or k < 1 or i > nx - 2 or j > ny - 2 or k > nz - 2:
        return
    g0 = 2 * b
    g1 = 2 * b + 1
    m0 = gm[g0, i, j, k]
    m1 = gm[g1, i, j, k]
    if m0 <= 1.0e-12 or m1 <= 1.0e-12:
        return
    d0 = wp.vec3(gm[g0, i + 1, j, k] - gm[g0, i - 1, j, k], gm[g0, i, j + 1, k] - gm[g0, i, j - 1, k], gm[g0, i, j, k + 1] - gm[g0, i, j, k - 1])
    d1 = wp.vec3(gm[g1, i + 1, j, k] - gm[g1, i - 1, j, k], gm[g1, i, j + 1, k] - gm[g1, i, j - 1, k], gm[g1, i, j, k + 1] - gm[g1, i, j, k - 1])
    nn = d1 - d0
    ln = wp.length(nn)
    if ln < 1.0e-20:
        return
    n = nn / ln
    v0 = gv[g0, i, j, k]
    v1 = gv[g1, i, j, k]
    vcm = (m0 * v0 + m1 * v1) / (m0 + m1)
    d = v0 - vcm                              # field 0 relative to the centre of mass
    dn = wp.dot(d, n)
    if dn <= 0.0:                             # separating: adhesion removes up to adh*dx^2*dt of normal impulse
        if adh > 0.0 and dn < 0.0:
            f = wp.min(1.0, adh * dx * dx * dt / (m0 * (-dn)))
            d2 = d - f * dn * n
            gv[g0, i, j, k] = vcm + d2
            gv[g1, i, j, k] = vcm - (m0 / m1) * d2
        return
    dt_ = d - dn * n
    lt = wp.length(dt_)
    if lt > 1.0e-12:
        dt_ = dt_ * wp.max(0.0, 1.0 - mu * dn / lt)
    gv[g0, i, j, k] = vcm + dt_
    gv[g1, i, j, k] = vcm - (m0 / m1) * dt_


@wp.kernel
def k_g2p(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33),
          env: wp.array(dtype=int), gid: wp.array(dtype=int), active: wp.array(dtype=int), gv: wp.array4d(dtype=wp.vec3),
          ttype: wp.array(dtype=int), tprm: wp.array(dtype=wp.vec3), tpos: wp.array2d(dtype=wp.vec3),
          tq: wp.array2d(dtype=wp.quat), tvel: wp.array2d(dtype=wp.vec3), tom: wp.array2d(dtype=wp.vec3), ntool: int,
          mid: wp.array(dtype=int), vol: wp.array(dtype=float), MAT: wp.array2d(dtype=float), ms: float,
          timp: wp.array2d(dtype=wp.vec3), ttrq: wp.array2d(dtype=wp.vec3), proj: int,
          lo: wp.vec3, hi: wp.vec3, inv_dx: float, dt: float):
    p = wp.tid()
    if active[p] == 0:
        return
    b = env[p]
    xp = (x[p] - lo) * inv_dx
    base = wp.vec3i(int(xp[0] - 0.5), int(xp[1] - 0.5), int(xp[2] - 0.5))
    fx = xp - wp.vec3(float(base[0]), float(base[1]), float(base[2]))
    w0 = qw(fx[0]); w1 = qw(fx[1]); w2 = qw(fx[2])
    nv = wp.vec3(0.0)
    nC = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                dpos = wp.vec3(float(i), float(j), float(k)) - fx
                wt = w0[i] * w1[j] * w2[k]
                g = gv[gid[p], base[0] + i, base[1] + j, base[2] + k]
                nv = nv + wt * g
                nC = nC + (4.0 * inv_dx * wt) * wp.outer(g, dpos)
    xn = x[p] + dt * nv
    # particle-level non-penetration: the grid contact acts on nodes inside a tool, so a particle can still drift up to
    # about one cell into it (quadratic B-spline support). Push such particles back to the surface and remove their
    # inward normal velocity relative to the tool (tangential motion and friction stay with the grid contact).
    for t in range(ntool * proj):
        r = tool_sdf(ttype[t], tprm[t], tpos[b, t], tq[b, t], xn)
        if r[0] < 0.0:
            nrm = wp.vec3(r[1], r[2], r[3])
            xn = xn - r[0] * nrm
            vt = tvel[b, t] + wp.cross(tom[b, t], xn - tpos[b, t])
            vn = wp.dot(nv - vt, nrm)
            if vn < 0.0:
                nv = nv - vn * nrm
                # the momentum removed here is pushed into the tool: count it in the tool force (same scaled mass as P2G)
                imp = (MAT[mid[p], P_RHO] * vol[p] * ms * vn) * nrm
                wp.atomic_add(timp, b, t, imp)
                wp.atomic_add(ttrq, b, t, wp.cross(xn - tpos[b, t], imp))
    v[p] = nv
    C[p] = nC
    pad = 1.6 / inv_dx
    xn = wp.vec3(wp.clamp(xn[0], lo[0] + pad, hi[0] - pad), wp.clamp(xn[1], lo[1] + pad, hi[1] - pad),
                 wp.clamp(xn[2], lo[2] + pad, hi[2] - pad))
    x[p] = xn


@wp.kernel
def k_tools(tpos: wp.array2d(dtype=wp.vec3), tq: wp.array2d(dtype=wp.quat), tvel: wp.array2d(dtype=wp.vec3),
            tom: wp.array2d(dtype=wp.vec3), dt: float):
    b, t = wp.tid()
    tpos[b, t] = tpos[b, t] + dt * tvel[b, t]
    w = tom[b, t]
    q = tq[b, t]
    dq = wp.quat(w[0], w[1], w[2], 0.0) * q
    tq[b, t] = wp.normalize(wp.quat(q[0] + 0.5 * dt * dq[0], q[1] + 0.5 * dt * dq[1], q[2] + 0.5 * dt * dq[2], q[3] + 0.5 * dt * dq[3]))


def stable_dt(P, dx, ms=1.0, cfl=0.3):
    """Explicit limit from the elastic wave speed (instantaneous modulus) and from the fastest branch as a viscosity."""
    P = np.atleast_2d(P)
    dts = []
    for p in P:
        Gs = p[P_G0] + p[P_G:P_G + NBR].sum()
        c = math.sqrt((p[P_K] + 4.0 / 3.0 * Gs) / (p[P_RHO] * ms))
        dts.append(cfl * dx / c)
    return min(dts)


class MPM:
    def __init__(self, B, lo, hi, dx, mats, tools, dt, ms=1.0, g=9.81, device="cuda:0", nb=NB,
                 contact_proj=0, contact_off=CONTACT_OFF, nf=1, mu_field=0.3, adh_field=0.0):
        """mats: (NMAT, NPAR); tools: list of dict(type, prm=(3,), mu, adh).
        contact_proj: particle-level non-penetration (1) or grid contact only (0); contact_off: grid contact surface
        pushed out by this many cells."""
        self.B, self.dx, self.dt, self.ms, self.dev = B, dx, dt, ms, device
        self.proj = int(contact_proj); self.coff = float(contact_off) * dx
        self.lo = np.asarray(lo, float); self.n_cells = np.ceil((np.asarray(hi) - self.lo) / dx).astype(int) + 1
        self.hi = self.lo + (self.n_cells - 1) * dx
        nx, ny, nz = self.n_cells.tolist()
        self.nf = int(nf)                                    # fields per env (2: two strands that must not fuse)
        self.mu_field, self.adh_field = (wp.array(np.broadcast_to(np.asarray(v, np.float32), (B,)).copy(), dtype=float, device=device)
                                         for v in (mu_field, adh_field))         # strand-strand friction and tack per env
        assert self.nf in (1, 2)
        self.gm = wp.zeros((B * self.nf, nx, ny, nz), dtype=float, device=device)
        self.gv = wp.zeros((B * self.nf, nx, ny, nz), dtype=wp.vec3, device=device)
        self.MAT = wp.array(np.asarray(mats, np.float32).reshape(-1, NPAR), dtype=float, device=device)
        self.mats_np = np.asarray(mats, float).reshape(-1, NPAR)
        self.T = len(tools); self.nb = nb
        T = max(self.T, 1)
        self.ttype = wp.array(np.array([t["type"] for t in tools] or [0], np.int32), dtype=int, device=device)
        self.tprm = wp.array(np.array([t["prm"] for t in tools] or [[0, 0, 0]], np.float32), dtype=wp.vec3, device=device)
        mu = np.array([t.get("mu", 0.5) for t in tools] or [0], np.float32)
        adh = np.array([t.get("adh", 0.0) for t in tools] or [0], np.float32)
        self.tmu = wp.array(np.tile(mu, (B, 1)), dtype=float, device=device)        # per env and tool (settable)
        self.tadh = wp.array(np.tile(adh, (B, 1)), dtype=float, device=device)
        z3 = np.zeros((B, T, 3), np.float32)
        q0 = np.zeros((B, T, 4), np.float32); q0[..., 3] = 1
        self.tpos = wp.array(z3, dtype=wp.vec3, device=device); self.tq = wp.array(q0, dtype=wp.quat, device=device)
        self.tvel = wp.array(z3, dtype=wp.vec3, device=device); self.tom = wp.array(z3, dtype=wp.vec3, device=device)
        self.timp = wp.zeros((B, T), dtype=wp.vec3, device=device); self.ttrq = wp.zeros((B, T), dtype=wp.vec3, device=device)
        self.gz = g / ms
        self.gdir = np.array([0.0, 0.0, -1.0])     # gravity direction (a rotated scene may change it)
        self.t = 0.0; self.t_imp = 0.0
        self.n = 0

    # ------------------------------------------------------------------ setup
    def set_particles(self, x, env, mid, vol, active=None, strength=None, fid=None):
        """fid: field id per particle (0 .. nf - 1), default 0."""
        fid_np = np.zeros(len(x), np.int32) if fid is None else np.asarray(fid, np.int32)
        self.fid_np = fid_np
        d = self.dev
        n = len(x); self.n = n
        self.x = wp.array(np.asarray(x, np.float32), dtype=wp.vec3, device=d)
        self.v = wp.zeros(n, dtype=wp.vec3, device=d)
        self.C = wp.zeros(n, dtype=wp.mat33, device=d)
        self.env = wp.array(np.asarray(env, np.int32), dtype=int, device=d)
        self.gid = wp.array(np.asarray(env, np.int32) * self.nf + fid_np, dtype=int, device=d)
        self.mid = wp.array(np.asarray(mid, np.int32), dtype=int, device=d)
        self.vol = wp.array(np.asarray(vol, np.float32), dtype=float, device=d)
        self.active = wp.array(np.ones(n, np.int32) if active is None else np.asarray(active, np.int32), dtype=int, device=d)
        self.strength = wp.array(np.ones(n, np.float32) if strength is None else np.asarray(strength, np.float32), dtype=float, device=d)
        self.J = wp.array(np.ones(n, np.float32), dtype=float, device=d)
        self.E = wp.zeros((n, self.nb + 1), dtype=wp.mat33, device=d)       # branches + plastic strain
        self.ep = wp.zeros(n, dtype=float, device=d)
        self.env_np = np.asarray(env, int); self.mid_np = np.asarray(mid, int)
        self.mass_np = self.mats_np[self.mid_np, P_RHO] * np.asarray(vol)
        self._graph = None

    def set_tools(self, pos=None, quat=None, vel=None, omega=None):
        """Arrays (B, T, 3) / (B, T, 4 as x, y, z, w). None keeps the current value."""
        for arr, val in ((self.tpos, pos), (self.tq, quat), (self.tvel, vel), (self.tom, omega)):
            if val is not None:
                arr.assign(np.asarray(val, np.float32))

    def set_materials(self, mats):
        """Replace the material table (same number of rows; in place, captured graphs stay valid). The caller keeps
        dt stable: pass materials whose instantaneous stiffness does not exceed the one dt was chosen for."""
        mats = np.asarray(mats, float).reshape(-1, NPAR)
        assert mats.shape == self.mats_np.shape
        self.MAT.assign(mats.astype(np.float32)); self.mats_np = mats

    def set_contact(self, mu=None, adh=None):
        """Per env and tool friction coefficient / adhesion strength [Pa], arrays (B, T) (e.g. a gripper that sticks
        while closed). In-place, so captured CUDA graphs stay valid."""
        if mu is not None:
            self.tmu.assign(np.asarray(mu, np.float32).reshape(self.B, -1))
        if adh is not None:
            self.tadh.assign(np.asarray(adh, np.float32).reshape(self.B, -1))

    # ------------------------------------------------------------------ stepping
    _grid_hook = None

    def substep(self):
        d = self.dev; B = self.B; nx, ny, nz = self.n_cells.tolist()
        lo = wp.vec3(*self.lo.tolist()); hi = wp.vec3(*self.hi.tolist())
        wp.launch(k_clear, dim=(B * self.nf, nx, ny, nz), inputs=[self.gm, self.gv], device=d)
        wp.launch(k_p2g, dim=self.n, inputs=[self.x, self.v, self.C, self.gid, self.mid, self.active, self.vol, self.J,
                                              self.E, self.ep, self.strength, self.MAT, self.gm, self.gv, lo, 1.0 / self.dx,
                                              self.dt, self.ms, self.nb], device=d)
        wp.launch(k_grid, dim=(B * self.nf, nx, ny, nz), inputs=[self.gm, self.gv, self.ttype, self.tprm, self.tmu, self.tadh,
                                                        self.tpos, self.tq, self.tvel, self.tom, self.timp, self.ttrq,
                                                        self.T, lo, self.dx, self.dt, wp.vec3(*(self.gdir * self.gz).tolist()), nx, ny, nz,
                                                        self.coff, self.nf], device=d)
        if self._grid_hook is not None:
            self._grid_hook()                   # subclass hook: extra grid boundary conditions (e.g. clamps)
        if self.nf == 2:                        # after the hook: clamp velocities must not override the contact
            wp.launch(k_field_contact, dim=(B, nx, ny, nz), inputs=[self.gm, self.gv, self.mu_field, self.adh_field, self.dx,
                                                                          self.dt, nx, ny, nz], device=d)
        wp.launch(k_g2p, dim=self.n, inputs=[self.x, self.v, self.C, self.env, self.gid, self.active, self.gv, self.ttype, self.tprm,
                                              self.tpos, self.tq, self.tvel, self.tom, self.T, self.mid, self.vol, self.MAT,
                                              self.ms, self.timp, self.ttrq, self.proj, lo, hi,
                                              1.0 / self.dx, self.dt], device=d)
        if self.T:
            wp.launch(k_tools, dim=(B, self.T), inputs=[self.tpos, self.tq, self.tvel, self.tom, self.dt], device=d)
        self.t += self.dt; self.t_imp += self.dt

    def advance(self, T):
        n = max(1, int(round(T / self.dt)))
        if str(self.dev).startswith("cuda") and n >= 8:
            # CUDA graph of 8 substeps (launch overhead dominates small kernels); remainder stepped normally
            if getattr(self, "_graph", None) is None:
                t0, ti = self.t, self.t_imp
                with wp.ScopedCapture(device=self.dev) as cap:
                    for _ in range(8):
                        self.substep()
                self._graph = cap.graph
                self.t, self.t_imp = t0, ti          # capture does not execute
            for _ in range(n // 8):
                wp.capture_launch(self._graph)
            self.t += 8 * (n // 8) * self.dt; self.t_imp += 8 * (n // 8) * self.dt
            n = n % 8
        for _ in range(n):
            self.substep()

    # ------------------------------------------------------------------ state (env blocks)
    STATE = ("x", "v", "C", "J", "E", "ep")

    def get_state(self):
        return {k: getattr(self, k).numpy().copy() for k in self.STATE}

    def set_state(self, st):
        for k in self.STATE:
            getattr(self, k).assign(st[k])
        self._graph = None

    def tool_force(self, reset=True):
        """Mean force and torque (about the tool origin) on each tool since the last reset, (B, T, 3) each [N, N m].
        Note: forces are physical (impulses are computed with the scaled mass and dt, so ms cancels only in the
        quasi-static limit)."""
        f = self.timp.numpy() / max(self.t_imp, 1e-12); tq = self.ttrq.numpy() / max(self.t_imp, 1e-12)
        if reset:
            self.timp.zero_(); self.ttrq.zero_(); self.t_imp = 0.0
        return f, tq

    def positions(self):
        return self.x.numpy()

    def kinetic_ratio(self):
        """Kinetic energy with the physical mass (not the scaled one) per env, J."""
        v = self.v.numpy()
        ke = 0.5 * self.mass_np * (v ** 2).sum(1)
        return np.bincount(self.env_np, weights=ke, minlength=self.B)
