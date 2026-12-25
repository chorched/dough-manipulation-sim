"""Why the simulator keeps one grid per strand: pull one strand along the other, with one shared grid and with two.

Two straight strands lie side by side on a bench, 1 mm apart, which is less than one grid cell. One gripper holds strand A at
its left end; another pulls strand B by its right end, 40 mm along A. Material-point methods average the velocity of
everything at a grid node, so on one shared grid the strands behave like one body. With one grid per strand (`nf=2` in mpm.py)
they meet through a contact law with friction and tack. Simulation only.

    python two_fields.py record --out two_fields.npz [--device cpu]        # about 30 min on a CPU
    python two_fields.py render two_fields.npz --gif two_fields.gif        # CPU
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import warp as wp

import dough
import mpm
import strands as S
import video

LENGTH, DX, PULL, SPEED = 0.12, 0.003, 0.040, 0.040      # strand length, grid spacing, pulled distance [m], speed [m/s]
TACK, FRICTION = 1000.0, 0.3                              # between the strands [Pa], [-]
FRAME, UNIT = 0.02, 1e-5                                  # seconds between frames, resolution of stored positions [m]


@wp.kernel
def k_hold_grid(gm: wp.array4d(dtype=float), gv: wp.array4d(dtype=wp.vec3), c: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                radius: float, height: float, lo: wp.vec3, dx: float, nf: int):
    """Grid nodes inside a gripper follow it. With two grids, each gripper acts only on the grid of its own strand."""
    g, i, j, k = wp.tid()
    if gm[g, i, j, k] <= 0.0:
        return
    x = lo + wp.vec3(float(i), float(j), float(k)) * dx
    for q in range(2):
        if nf == 2 and q != g:
            continue
        r = x - c[q]
        if r[0] * r[0] + r[1] * r[1] < radius * radius and wp.abs(r[2]) < height:
            gv[g, i, j, k] = v[q]


@wp.kernel
def k_hold_particles(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), held: wp.array(dtype=int),
                     ref: wp.array(dtype=wp.vec3), c: wp.array(dtype=wp.vec3), vc: wp.array(dtype=wp.vec3)):
    p = wp.tid()
    q = held[p]
    if q >= 0:
        x[p] = c[q] + ref[p]
        v[p] = vc[q]
        C[p] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def k_hold_move(c: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), dt: float):
    q = wp.tid()
    c[q] = c[q] + dt * v[q]


class PullMPM(mpm.MPM):
    def hold(self, held, centers):
        vec = lambda a: wp.array(np.asarray(a, np.float32), dtype=wp.vec3, device=self.dev)
        self.held = wp.array(held.astype(np.int32), dtype=int, device=self.dev)
        self.ref = vec(self.x.numpy() - centers[np.clip(held, 0, 1)])
        self.centers, self.speed = vec(centers), vec(np.zeros((2, 3)))

    def _grid_hook(self):
        wp.launch(k_hold_grid, dim=self.gm.shape, device=self.dev,
                  inputs=[self.gm, self.gv, self.centers, self.speed, S.JAW / 2 + 0.5 * self.dx, S.RADIUS + 0.5 * self.dx,
                          wp.vec3(*self.lo.tolist()), self.dx, self.nf])

    def substep(self):
        super().substep()
        wp.launch(k_hold_move, dim=2, inputs=[self.centers, self.speed, self.dt], device=self.dev)
        wp.launch(k_hold_particles, dim=self.n, device=self.dev, inputs=[self.x, self.v, self.C, self.held, self.ref, self.centers, self.speed])


def two_strands(h):
    along, across = np.arange(-LENGTH / 2 + h / 2, LENGTH / 2, h), np.arange(-S.RADIUS + h / 2, S.RADIUS, h)
    p = np.stack(np.meshgrid(along, across, across, indexing="ij"), -1).reshape(-1, 3)
    p = p[p[:, 1] ** 2 + p[:, 2] ** 2 <= S.RADIUS ** 2] + [0, 0, S.RADIUS]
    return np.concatenate([p - [0, S.R_HELIX, 0], p + [0, S.R_HELIX, 0]]), np.repeat([0, 1], len(p))


def pull(grids, device):
    """One run. Returns the frames, the strand ids and what happened to the strands."""
    h, P = DX / 2, dough.nominal()
    half = (0.2, 0.2, 0.01)
    bench = dict(type=mpm.BOX, prm=half, mu=0.5, adh=0.0)
    sim = PullMPM(1, (-0.11, -0.04, -0.012), (0.11, 0.04, 0.04), DX, P[None], [bench], mpm.stable_dt(P, DX, 1.0, cfl=0.3),
                  nf=grids, mu_field=FRICTION, adh_field=TACK, device=device)
    x, strand = two_strands(h)
    zero = np.zeros(len(x), int)
    sim.set_particles(x, zero, zero, np.full(len(x), h ** 3), fid=strand if grids == 2 else None)
    q = np.zeros((1, 1, 4))
    q[..., 3] = 1
    sim.set_tools(pos=np.array([[[0, 0, -half[2]]]]), quat=q, vel=np.zeros((1, 1, 3)), omega=np.zeros((1, 1, 3)))
    held = np.full(len(x), -1)
    held[(strand == 0) & (x[:, 0] < -LENGTH / 2 + S.JAW)] = 0
    held[(strand == 1) & (x[:, 0] > LENGTH / 2 - S.JAW)] = 1
    end = LENGTH / 2 - S.JAW / 2
    sim.hold(held, np.array([[-end, -S.R_HELIX, S.RADIUS], [end, S.R_HELIX, S.RADIUS]]))
    sim.advance(0.2)
    start, frames = sim.positions().copy(), [sim.positions().copy()]
    for speed, t in ((SPEED, PULL / SPEED), (0.0, 0.3)):
        sim.speed.assign(np.array([[0, 0, 0], [speed, 0, 0]], np.float32))
        for _ in range(round(t / FRAME)):
            sim.advance(FRAME)
            frames.append(sim.positions().copy())
    moved = 1e3 * (frames[-1] - start)[:, 0]
    result = dict(A_moved_mm=float(moved[(strand == 0) & (held < 0)].mean()), B_moved_mm=float(moved[strand == 1].mean()),
                  A_in_one_piece=S.connected_share(frames[-1][strand == 0], h), B_in_one_piece=S.connected_share(frames[-1][strand == 1], h))
    return np.stack(frames), strand, result


def record(out, device):
    data, results = {}, {}
    for name, grids in (("one_grid", 1), ("two_grids", 2)):
        frames, data["strand"], results[name] = pull(grids, device)
        data[name] = np.round(frames / UNIT).astype(np.int16)
        print(name, results[name], flush=True)
    np.savez_compressed(out, **data)
    out.with_suffix(".json").write_text(json.dumps(dict(pulled_mm=1e3 * PULL, tack_Pa=TACK, friction=FRICTION, grid_mm=1e3 * DX, warp=wp.__version__, **results), indent=1))


TITLES = dict(two_grids="One grid per strand (used in this study)", one_grid="One shared grid")
VERDICT = dict(two_grids="slides along the other strand, both stay whole", one_grid="sticks to the other strand and tears at the gripper")
H_VIEW, H_TEXT = 170, 50


def view():
    p = video.scene()
    p.window_size = (2 * video.W, 2 * H_VIEW)
    p.camera.position, p.camera.focal_point, p.camera.up = (0.25, 0.30, 0.02), (0.008, 0.0, 0.02), (0.0, -1.0, 0.0)
    p.camera.parallel_scale = 0.022
    return p


def frame(clip, i):
    """Both runs at recorded frame i as one image."""
    import pyvista as pv
    from PIL import Image, ImageDraw
    d, plotter, rows = np.load(clip), view(), []
    strand, end = d["strand"], LENGTH / 2 - S.JAW / 2
    pulled = min(i * FRAME * SPEED, PULL)
    turn = lambda p: p[:, [2, 1, 0]]                                     # the camera of video.py looks along the first axis
    for name in ("two_grids", "one_grid"):
        x = d[name] * UNIT
        plotter.clear_actors()
        plotter.add_mesh(pv.Box((-0.004, 0.0, -0.1, 0.1, -0.2, 0.3)), color="#55606b", ambient=0.35, specular=0.0)
        for s in (0, 1):
            v, t = video.surface(turn(x[i][strand == s]), DX / 2)
            mesh = pv.PolyData(v, np.c_[np.full(len(t), 3), t]).smooth_taubin(n_iter=20, pass_band=0.08)
            plotter.add_mesh(mesh, color=video.DOUGH[s], smooth_shading=True, ambient=0.28, diffuse=0.8, specular=0.12, specular_power=12)
        for z, y in ((-end, -S.R_HELIX), (end + pulled, S.R_HELIX)):     # each gripper as a bar across the top of its strand
            box = pv.Box((2 * S.RADIUS, 2 * S.RADIUS + 0.004, y - S.RADIUS, y + S.RADIUS, z - S.JAW / 2, z + S.JAW / 2))
            plotter.add_mesh(box, color="#8fa3b5", ambient=0.3, specular=0.3)
        im = Image.fromarray(plotter.screenshot(return_img=True)).resize((video.W, H_VIEW), Image.LANCZOS)
        ImageDraw.Draw(im).text((8, H_VIEW - 17), "simulation", fill="#c5ced6", font=video.font(11))
        moved = 1e3 * (x[i] - x[0])[strand == 1, 0].mean()
        text = Image.new("RGB", (video.W, H_TEXT), "white")
        draw = ImageDraw.Draw(text)
        draw.text((12, 6), TITLES[name], fill="#1b2733", font=video.font(16, True))
        last = i == len(x) - 1
        draw.text((12, 28), f"gripper pulled {1e3 * pulled:.0f} mm, strand moved {moved:.0f} mm on average" + (f": {VERDICT[name]}" if last else ""),
                  fill=("#1a7f4b" if name == "two_grids" else "#c0392b") if last else "#4a5a68", font=video.font(13, last))
        rows += [np.asarray(text), np.asarray(im)]
    plotter.close()
    return np.concatenate(rows)


def render(clip, gif):
    n = len(np.load(clip)["two_grids"])
    index = [*range(0, n - 1, 2), n - 1]
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        video.write_gif(gif, list(pool.map(frame, [clip] * len(index), index)), 10, 2.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="job", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", type=Path, default=Path("two_fields.npz"))
    r.add_argument("--device", default="cuda:0")
    v = sub.add_parser("render")
    v.add_argument("clip", type=Path)
    v.add_argument("--gif", type=Path, default=Path("two_fields.gif"))
    a = ap.parse_args()
    record(a.out, a.device) if a.job == "record" else render(a.clip, a.gif)


if __name__ == "__main__":
    main()
