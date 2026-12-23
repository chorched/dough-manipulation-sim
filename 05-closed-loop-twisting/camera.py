"""Top-down depth camera and turn counting from the height image alone.

The estimator gets a noisy height image with missing pixels, the camera pose, the nominal strand size and the gripper
positions. It gets no colours, no strand ids and no hidden dough.

Across the axis, two touching strands look like the upper envelope of two circles at +-R (cos phi, sin phi). Both strands
look the same, so one image row gives phi only modulo half a turn, and following phi alone loses turns where the twist is
tight. The slant of the grooves is therefore fitted too: every row is compared with templates for each phase and each
twist rate, and dynamic programming finds the path along the strand on which phase and rate agree.
"""
import math

import numpy as np
import torch

import strands as S

PIXEL, Y_HALF = 0.001, 0.030         # pixel size and half width of the image [m]
ROW = 0.002                          # distance between evaluated rows [m]
N_PHASE, K_MAX = 60, 14              # phase bins per half turn; largest twist rate in phase bins per row (58 turns/m)
MISS = 0.004                         # height error at which a pixel counts as missed [m]
BEND, SLIP = 2e-4, 1e-4              # path cost of a changing twist rate and of a phase that slips by one bin


def render(x, r_particle, z_max, gen, depth_std=0.0003, dropout=0.02):
    """Particles x (B, N, 3) -> height images (B, nz, ny) with noise; nan where nothing or no reading."""
    B, N, _ = x.shape
    nz, ny = int(z_max / PIXEL), int(2 * Y_HALF / PIXEL)
    k = int(math.ceil(r_particle / PIXEL))
    H = torch.full((B * nz * ny,), -1e9, device=x.device)
    b = torch.arange(B, device=x.device)[:, None]
    iz, iy = torch.floor(x[..., 2] / PIXEL).long(), torch.floor((x[..., 1] + Y_HALF) / PIXEL).long()
    for dz in range(-k, k + 1):
        for dy in range(-k, k + 1):
            u, w = iz + dz, iy + dy
            d2 = ((u + 0.5) * PIXEL - x[..., 2]) ** 2 + ((w + 0.5) * PIXEL - Y_HALF - x[..., 1]) ** 2
            s = (d2 < r_particle ** 2) & (u >= 0) & (u < nz) & (w >= 0) & (w < ny)
            top = x[..., 0] + torch.sqrt((r_particle ** 2 - d2).clamp(min=0))
            H.scatter_reduce_(0, ((b * nz + u) * ny + w)[s], top[s], "amax")
    H = H.view(B, nz, ny)
    H = torch.where(H < -1e8, torch.nan, H) + depth_std * torch.randn((B, nz, ny), device=x.device, generator=gen)
    return torch.where(torch.rand((B, nz, ny), device=x.device, generator=gen) < dropout, torch.nan, H)


def templates():
    """Height profile across the pair for every twist rate and phase: (2 K_MAX + 1, N_PHASE, ny), nan beside the dough."""
    y = (np.arange(int(2 * Y_HALF / PIXEL)) + 0.5) * PIXEL - Y_HALF
    phase = np.arange(N_PHASE) * math.pi / N_PHASE
    T = np.full((2 * K_MAX + 1, N_PHASE, len(y)), -np.inf)
    for q, k in enumerate(range(-K_MAX, K_MAX + 1)):
        rate = k / (2 * N_PHASE) / ROW                                       # turns per metre
        for side in (1, -1):
            for dz in np.arange(-S.RADIUS, S.RADIUS + 1e-9, 0.0005):         # tube centre dz beside this row
                a, r2 = phase + 2 * math.pi * rate * dz, S.RADIUS ** 2 - dz ** 2
                if r2 <= 0:
                    continue
                d2 = (y[None] - side * S.R_HELIX * np.sin(a)[:, None]) ** 2
                h = side * S.R_HELIX * np.cos(a)[:, None] + np.sqrt(np.clip(r2 - d2, 0, None))
                T[q] = np.maximum(T[q], np.where(d2 < r2, h, -np.inf))
    T[~np.isfinite(T)] = np.nan
    return T


class TurnCounter:
    """Counts the turns between the grippers for a batch of height images."""

    def __init__(self, device, stride=2, shifts=range(-6, 7, 2)):
        T = templates()
        self.stride = stride
        self.T = torch.stack([torch.as_tensor(np.roll(T, s, 2)[..., ::stride], dtype=torch.float32, device=device) for s in shifts])
        self.nk, self.m = self.T.shape[1:3]
        self.rates = torch.arange(self.nk, device=device) - self.nk // 2
        self.moves = [(dk, e) for dk in range(-2, 3) for e in (-1, 0, 1)]     # change of rate, slip of phase
        phase = torch.arange(self.m, device=device)
        self.source = torch.stack([(phase[None] - self.rates[:, None] - e) % self.m for _, e in self.moves])

    def cost(self, rows):
        """Mean clipped height error of rows (n, ny) for every rate and phase, over sideways shifts and free offset."""
        rows, out = rows[:, ::self.stride], []
        for c in rows.split(192):
            best = None
            fh, hz = torch.isfinite(c)[:, None, None], torch.nan_to_num(c)[:, None, None]
            for T in self.T:
                ft = torch.isfinite(T)[None]
                both, one = ft & fh, (ft ^ fh).sum(-1)
                n = both.sum(-1)
                d = torch.where(both, hz - torch.nan_to_num(T)[None], 0.0)
                offset = (d.sum(-1) / n.clamp(min=1))[..., None]
                d = torch.where(both, (d - offset).abs().clamp(max=MISS), 0.0)
                q = (d.sum(-1) + MISS * one) / (n + one).clamp(min=1)
                best = q if best is None else torch.minimum(best, q)
            out.append(best)
        return torch.cat(out)

    def track(self, C):
        """Cheapest path through C (B, n, rates, phases) -> turns accumulated along the rows (B, n)."""
        B, n, nk, m = C.shape
        penalty = torch.tensor([BEND * abs(dk) + SLIP * abs(e) for dk, e in self.moves], device=C.device)
        acc, back = C[:, 0], []
        for i in range(1, n):
            options = []
            for q, (dk, e) in enumerate(self.moves):
                s = acc
                if dk:
                    s = torch.full_like(acc, torch.inf)
                    a, b = max(dk, 0), nk + min(dk, 0)
                    s[:, a:b] = acc[:, a - dk:b - dk]
                options.append(torch.gather(s, 2, self.source[q].expand(B, nk, m)) + penalty[q])
            best, move = torch.stack(options).min(0)
            back.append(move)
            acc = best + C[:, i]
        last = acc.reshape(B, -1).argmin(1)
        k, j = last // m, last % m
        step = torch.zeros((B, n), device=C.device)
        b = torch.arange(B, device=C.device)
        dks, es = (torch.tensor([x[i] for x in self.moves], device=C.device) for i in (0, 1))
        for i in range(n - 1, 0, -1):
            move = back[i - 1][b, k, j]
            d = self.rates[k] + es[move]
            step[:, i] = d
            j, k = (j - d) % m, k - dks[move]
        return step.cumsum(1) / (2 * m)

    def features(self, H, lo, hi):
        """Between lo and hi (B,) [m]: turns, narrowest width, highest and lowest mean height, largest sideways offset."""
        B, nz, ny = H.shape
        n = int(math.ceil(float((hi - lo).max()) / ROW)) + 1
        z = lo[:, None] + torch.arange(n, device=H.device) * ROW
        ok = z <= hi[:, None]
        rows = torch.gather(H, 1, (z / PIXEL).long().clamp(0, nz - 1)[..., None].expand(B, n, ny))
        C = torch.where(ok[..., None, None], self.cost(rows.reshape(B * n, ny)).view(B, n, self.nk, self.m), 0.0)
        u, last = self.track(C), ok.sum(1) - 1
        turns = u[torch.arange(B, device=H.device), last] * (hi - lo) / (last * ROW).clamp(min=ROW)
        seen = torch.isfinite(rows)
        count = seen.sum(-1).clamp(min=1)
        y = (torch.arange(ny, device=H.device) + 0.5) * PIXEL - Y_HALF
        width = torch.nn.functional.avg_pool1d((count * PIXEL)[:, None], 3, 1, 1, count_include_pad=False)[:, 0]
        height, side = torch.nan_to_num(rows).sum(-1) / count, (seen * y).sum(-1) / count
        inside, outside = torch.where(ok, 1.0, 0.0), torch.where(ok, 0.0, 1.0)
        return torch.stack([turns, (width + outside).min(1).values, (height * inside - outside).max(1).values,
                            (height * inside + outside).min(1).values, (side.abs() * inside).max(1).values], 1)
