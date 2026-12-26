"""Record one piece under two controllers and render both, one above the other.

    python video.py record --piece 12 --out clip.npz        # GPU, a few minutes
    python video.py render clip.npz --gif twist.gif         # CPU; needs pyvista, scikit-image and pillow
    python video.py render clip.npz --mp4 twist.mp4         # smoother, real time; needs ffmpeg

The dough surface is a density iso-surface of the particles. The two strand colours are for the viewer only: the
controller sees the grey height image below the second view: one per decision, drawn here again with the same noise model,
next to the count that the controller had at that moment. The jaws are drawn where the idealised grips are; they have no
contact model and do not hide any dough from the camera.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import strands as S

FRAME, UNIT, SPACING = 0.02, 1e-5, 0.0015    # seconds between recorded frames, resolution of stored positions [m], particle spacing [m]
NAMES = dict(fixed="Fixed program, no camera", feedback="Camera feedback + springback prediction")
STATE = ("decision", "commanded", "turned", "seen", "z_left", "z_right", "lift")
VIEW_Z = 0.13                                # middle of the views along the strands [m]
DOUGH = ("#efd9ad", "#c98f4e")
W, H_VIEW, H_TEXT, H_CAM = 800, 188, 50, 136
METRES = 0.060 / H_VIEW                      # size of one pixel of the views, so that the camera image lines up with them


def watch(env, read=lambda env: env.seen[0]):
    """Keep particles and state of the first piece after every tick. Returns the two lists that fill up. `read` gives the turns
    that the controller had at that moment."""
    frames, state = [], []

    def keep(env):
        frames.append(np.round(env.particles()[0] / UNIT).astype(np.int16))
        state.append((env.k, env.commanded[0], env.turned[0], read(env), *env.z[0], env.lift[0]))
    env.recorder = keep
    return frames, state


def record(piece, seed, n, runs, out):
    """runs: name -> (controller, parameters). Side effects: GPU, writes `out`."""
    import controllers
    import env as E
    from run import episode
    pieces = E.take(E.sample_pieces(np.random.default_rng(seed), n), np.array([piece]))
    data = dict(piece=piece, strand=S.lying_pair(0.0015)[1])
    for name, (ctrl, par) in runs.items():
        env = E.TwistEnv(1)
        frames, state = watch(env)
        rows, _ = episode(env, pieces, controllers.ALL[ctrl], par)
        data |= {f"{name}_x": np.stack(frames), f"{name}_state": np.array(state), f"{name}_turns": rows[0]["metrics"]["turns"]}
        print(name, rows[0]["metrics"]["turns"], rows[0]["ok"])
    np.savez_compressed(out, **data)


def surface(p, spacing, cell=0.001):
    """Closed surface around the particles p (n, 3) of one strand: (vertices, triangles)."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    lo = p.min(0) - 6 * cell
    shape = np.ceil((p.max(0) - lo) / cell).astype(int) + 7
    q = (p - lo) / cell
    base = np.floor(q).astype(int)
    f = q - base
    grid = np.zeros(shape)
    for c in np.ndindex(2, 2, 2):                                        # trilinear, so that the surface does not flicker
        np.add.at(grid, tuple((base + c).T), np.prod(np.where(c, f, 1 - f), 1))
    grid = gaussian_filter(grid, 0.9 * spacing / cell) * (spacing / cell) ** 3
    v, t, _, _ = marching_cubes(grid, 0.45)
    return v * cell + lo, t


def jaws(angle, z, x, gap):
    """The two finger blocks of one gripper, turned by `angle` about the strand axis at height x."""
    import pyvista as pv
    out = []
    for side in (-1, 1):
        a, b = sorted((side * gap, side * (gap + 0.007)))
        box = pv.Box((-0.011, 0.011, a, b, z - S.JAW / 2, z + S.JAW / 2)).triangulate()
        out.append(box.rotate_z(np.degrees(angle)).translate((x, 0, 0)))
    return out


def draw(plotter, x, strand, spacing, st, t_release):
    """One simulation view as an RGB array."""
    import pyvista as pv
    plotter.clear_actors()
    plotter.add_mesh(pv.Box((S.BENCH_X - 0.004, S.BENCH_X, -0.075, 0.075, -0.05, 0.32)), color="#55606b", ambient=0.35, specular=0.0)
    for s in (0, 1):
        v, t = surface(x[strand == s], spacing)
        mesh = pv.PolyData(v, np.c_[np.full(len(t), 3), t]).smooth_taubin(n_iter=20, pass_band=0.08)
        plotter.add_mesh(mesh, color=DOUGH[s], smooth_shading=True, ambient=0.28, diffuse=0.8, specular=0.12, specular_power=12)
    open_ = 0.0 if t_release < 0 else min(t_release / 0.25, 1) * 0.022
    for side, z in ((-1, st["z_left"]), (1, st["z_right"])):
        for mesh in jaws(side * np.pi * st["commanded"], z, st["lift"], 0.0125 + open_):
            plotter.add_mesh(mesh, color="#8fa3b5", ambient=0.3, specular=0.3, opacity=1.0 if t_release < 0 else max(0.0, 1 - t_release / 0.3))
    return plotter.screenshot(return_img=True)


def scene():
    import pyvista as pv
    p = pv.Plotter(off_screen=True, window_size=(2 * W, 2 * H_VIEW), lighting="none")
    p.set_background("#55606b")
    for pos, k in (((0.5, 0.35, -0.1), 0.75), ((0.4, -0.5, 0.35), 0.35)):
        p.add_light(pv.Light(position=pos, focal_point=(0, 0, 0.12), intensity=k, light_type="scene light"))
    p.camera.parallel_projection = True
    p.camera.position, p.camera.focal_point, p.camera.up = (0.45, 0.24, VIEW_Z), (0.0, 0.0, VIEW_Z), (0.0, -1.0, 0.0)
    p.camera.parallel_scale = H_VIEW * METRES / 2
    p.camera.clipping_range = (0.05, 2.0)
    return p


def font(size, bold=False):
    from matplotlib import font_manager
    from PIL import ImageFont
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")), size)


def camera_strip(x, st, seed, over):
    """What the controller gets: the height image of particles x at the last decision and the turns counted in it. Black if that
    image was lost (turns nan)."""
    import torch
    from PIL import Image, ImageDraw
    import camera
    H = camera.render(torch.as_tensor(x[None], dtype=torch.float32), SPACING, S.LENGTH + 0.01, torch.Generator().manual_seed(seed))[0].numpy()
    grey = np.nan_to_num(np.clip(60 + 190 * (H - st["lift"] + 0.012) / 0.028, 60, 250), nan=0).astype(np.uint8).T
    scale = camera.PIXEL / METRES
    lost = st["decision"] > 0 and np.isnan(st["seen"])
    im = Image.fromarray(grey * (not lost)).resize((round(grey.shape[1] * scale), round(grey.shape[0] * scale)), Image.NEAREST)
    out = Image.new("RGB", (W, H_CAM), "black")
    out.paste(im, (round(W / 2 - VIEW_Z / METRES), (H_CAM - im.height) // 2 + 10))
    d = ImageDraw.Draw(out)
    d.rectangle((0, 0, W, 21), fill="black")
    d.text((12, 4), "Last image before release" if over else "What the camera sees (depth)", fill="white", font=font(12, True))
    text = "image lost" if lost else f"turns counted: {st['seen']:.2f}" if st["decision"] > 0 else "turns counted: -"
    d.text((W - 12 - d.textlength(text, font(12, True)), 4), text, fill="white", font=font(12, True))
    return np.asarray(out)


def caption(title, st, final, t_release):
    """Text strip: method, live turns, bar with the accepted band."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H_TEXT), "white")
    d = ImageDraw.Draw(im)
    d.text((12, 6), title, fill="#1b2733", font=font(16, True))
    done = t_release > 0.5
    turns = final if done else st["turned"]
    good = abs(final - S.TARGET) <= S.TOLERANCE
    label = ("released: " if done else "gripped: " if t_release < 0 else "releasing") + (f"{turns:.2f} turns" if done or t_release < 0 else "")
    if done:
        label += "  in tolerance" if good else "  out of tolerance"
    d.text((12, 28), label, fill=("#1a7f4b" if good else "#c0392b") if done else "#4a5a68", font=font(13, done))
    x = lambda t: 470 + 300 * t / 4
    d.rectangle((x(0), 14, x(4), 24), fill="#e8ecef")
    if done or t_release < 0:
        d.rectangle((x(0), 14, x(turns), 24), fill=("#1a7f4b" if good else "#c0392b") if done else "#7d93a6")
    d.rectangle((x(S.TARGET - S.TOLERANCE), 10, x(S.TARGET + S.TOLERANCE), 28), outline="#1a7f4b", width=2)
    d.text((x(S.TARGET) - 93, 31), f"accepted after release: {S.TARGET} ± {S.TOLERANCE}", fill="#1a7f4b", font=font(11))
    return np.asarray(im)


def frame(clip, i, release, names, cameras):
    """The view of every controller in `names` (name -> title) at recorded frame i, with the camera image below those in `cameras`."""
    from PIL import Image, ImageDraw
    d, view, rows = np.load(clip), scene(), []
    t = (i - release) * FRAME
    for name, title in names.items():
        states = d[f"{name}_state"]
        st = dict(zip(STATE, states[i]))
        im = draw(view, d[f"{name}_x"][i] * UNIT, d["strand"], SPACING, st, t)
        im = Image.fromarray(im).resize((W, H_VIEW), Image.LANCZOS)
        ImageDraw.Draw(im).text((8, H_VIEW - 17), "simulation", fill="#c5ced6", font=font(11))
        rows += [caption(title, st, float(d[f"{name}_turns"]), t), np.asarray(im)]
        if name in cameras:
            k = int(np.flatnonzero(states[:, 0] == states[i, 0])[0])    # the last image was taken when this decision was made
            rows.append(camera_strip(d[f"{name}_x"][k] * UNIT, dict(zip(STATE, states[k])), k, t >= 0))
    view.close()
    return np.concatenate(rows)


def write_gif(gif, frames, fps, hold):
    from PIL import Image
    some = Image.fromarray(np.concatenate([frames[0], frames[len(frames) // 3], frames[-1]]))      # one palette for the whole GIF
    palette = some.quantize(192, dither=Image.Dither.NONE)
    q = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    q[0].save(gif, save_all=True, append_images=q[1:], loop=0, duration=[1000 // fps] * (len(q) - 1) + [int(hold * 1000)], optimize=False)
    print(f"{gif}: {len(q)} frames, {Path(gif).stat().st_size / 1e6:.1f} MB")


def write_mp4(mp4, frames, fps, hold):
    import subprocess
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in [*frames, *[frames[-1]] * round(hold * fps)]), check=True)
    print(f"{mp4}: {len(frames)} frames, {Path(mp4).stat().st_size / 1e6:.1f} MB")


def render(clip, gif=None, mp4=None, still=None, hold=2.5, names=NAMES, cameras=("feedback",)):
    """Side effects: writes the GIF (0.8 x real time), the MP4 (real time) and the last frame as PNG, each if asked."""
    from PIL import Image
    state = np.load(clip)[f"{next(iter(names))}_state"]
    n = len(state)
    release = int(np.flatnonzero(state[:, 0] == state[-1, 0])[0]) + round(0.2 / FRAME) - 1
    slow, fast = [*range(0, n - 1, 4), n - 1], [*range(0, n - 1, 2), n - 1]
    index = fast if mp4 else slow if gif else [n - 1]
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        frames = dict(zip(index, pool.map(frame, [clip] * len(index), index, [release] * len(index), [names] * len(index), [cameras] * len(index))))
    if still:
        Image.fromarray(frames[n - 1]).save(still)
    if gif:
        write_gif(gif, [frames[i] for i in slow], 10, hold)
    if mp4:
        write_mp4(mp4, [frames[i] for i in fast], 25, hold)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="job", required=True)
    r = sub.add_parser("record")
    r.add_argument("--piece", type=int, required=True)
    r.add_argument("--seed", type=int, default=220)
    r.add_argument("--n", type=int, default=64, help="size of the batch the piece number refers to")
    r.add_argument("--out", type=Path, default=Path("clip.npz"))
    v = sub.add_parser("render")
    v.add_argument("clip", type=Path)
    v.add_argument("--gif", type=Path)
    v.add_argument("--mp4", type=Path)
    v.add_argument("--still", type=Path)
    a = ap.parse_args()
    if a.job == "record":
        record(a.piece, a.seed, a.n, dict(fixed=("fixed", {}), feedback=("feedback_predict", {})), a.out)
    else:
        if not (a.gif or a.mp4 or a.still):
            ap.error("give --gif, --mp4 or --still")
        render(a.clip, a.gif, a.mp4, a.still)


if __name__ == "__main__":
    main()
