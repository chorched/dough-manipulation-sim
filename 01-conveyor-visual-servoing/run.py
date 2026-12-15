import numpy as np, json, sys
from sim import *

V_NOM = 0.10
VMAX = 0.4
AMAX = 2.0
TAU = 0.05
WMAX = 2.0
GAIN = 4.0
GAIN_YAW = 4.0
DESC_V = 0.12
T_MAX = 6.0


class KF:
    """constant-velocity KF on [x,y,vx,vy], with timestamped (delayed) measurements"""

    def __init__(self, p, t, q=0.05, r=0.003):
        self.x = np.r_[p, 0, 0]
        self.P = np.diag([1e-4, 1e-4, 0.05**2, 0.05**2])
        self.t = t
        self.q = q
        self.r = r

    def _pred(self, x, P, dt):
        A = np.eye(4)
        A[0, 2] = A[1, 3] = dt
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        return A @ x, A @ P @ A.T + self.q**2 * G @ G.T

    def update(self, z, t):
        self.x, self.P = self._pred(self.x, self.P, t - self.t)
        self.t = t
        Hm = np.eye(2, 4)
        S = Hm @ self.P @ Hm.T + self.r**2 * np.eye(2)
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - Hm @ self.x)
        self.P = (np.eye(4) - K @ Hm) @ self.P

    def at(self, t):
        return self._pred(self.x, self.P, t - self.t)[0]


def episode(mode, rng, latency=0.1, speed_err=0.25, scene=None, calib_err=True, max_wait=1.5, on_step=None):
    """on_step(t, scene, tool, yaw): optional observer, called once per control step (used by animate.py only)."""
    sc = scene or Scene()
    if calib_err:  # hand-eye extrinsic error (+-2 mm, +-1 deg), focal length error (+-3 %), timestamp error
        sc.set_cam_error(rng.uniform(-0.002, 0.002, 2), np.deg2rad(rng.uniform(-1, 1)))
        CALIB["f_scale"] = 1 + rng.uniform(-0.03, 0.03)
        ts_err = 0.01
        jit = 0.02
    else:
        sc.set_cam_error([0, 0], 0)
        CALIB["f_scale"] = 1.0
        ts_err = 0.0
        jit = 0.0
    v_true = V_NOM * (1 + rng.uniform(-speed_err, speed_err))
    vy = rng.uniform(-0.01, 0.01)
    wz = rng.uniform(-0.1, 0.1)
    pcs = []
    x0 = -0.07
    offs = [0.0, -rng.uniform(0.22, 0.30), rng.uniform(0.22, 0.30)]
    for i in range(N_PIECES):
        a, b, c = rng.uniform(0.045, 0.075), rng.uniform(0.025, 0.045), rng.uniform(0.012, 0.03)
        tint = rng.uniform(-0.06, 0.06, 3)
        pcs.append(
            dict(
                p0=np.array([x0 + offs[i], rng.uniform(-0.04, 0.04) if i else rng.uniform(-0.05, 0.05), c]),
                yaw0=rng.uniform(-np.pi / 2, np.pi / 2),
                size=[a, b, c],
                rgba=np.r_[np.clip(np.array([0.87, 0.74, 0.52]) + tint, 0, 1), 1],
            )
        )

    def piece_state(i, t):
        q = pcs[i]
        return q["p0"] + np.array([v_true * t, vy * t, 0]), q["yaw0"] + wz * t

    tool = np.array([0, 0, HOVER])
    yaw = 0.0
    vel = np.zeros(3)
    wyaw = 0.0
    queue = []
    next_cap = 0.0
    kf = None
    yaw_est = None
    yaw_t = 0
    yaw_rate = 0.0
    last_off = None
    thick = None
    settled = 0.0
    descending = False
    prev_uv = None
    n_meas = 0
    n_lost = 0

    def world_meas(f, tp, ty):
        Z = tp[2] - f["z_top"] * 0 - 0  # distance camera->top of dough along optical axis ~ depth
        cx, cy = img_to_cam(f["u"], f["v"], f["z_mid"])
        R = np.array([[np.cos(ty), -np.sin(ty)], [np.sin(ty), np.cos(ty)]])
        return tp[:2] + R @ np.array([cx, cy]), wrap_pi2(ty - f["th"]), f["belt"] - f["z_top"]

    # open loop: single look at t=0
    if mode == "open_loop":
        for i in range(N_PIECES):
            p, a = piece_state(i, 0)
            sc.set_piece(i, p, a, pcs[i]["size"], pcs[i]["rgba"])
        sc.set_tool(tool, yaw)
        img, dep = sc.render(rng)
        f = perceive(img, dep)
        if f is None:
            return dict(success=False, reason="no_detect")
        p_ol, a_ol, thick = world_meas(f, tool, yaw)
    t = 0.0
    while t < T_MAX:
        for i in range(N_PIECES):
            p, a = piece_state(i, t)
            sc.set_piece(i, p, a, pcs[i]["size"], pcs[i]["rgba"])
        # --- camera capture (delivered after latency) ---
        if mode != "open_loop" and t >= next_cap - 1e-9:
            sc.set_tool(tool, yaw)
            img, dep = sc.render(rng)
            queue.append(
                (t + latency + rng.uniform(0, jit), t + rng.uniform(-ts_err, ts_err), tool.copy(), yaw, img, dep)
            )
            next_cap += VIS_DT
        while queue and queue[0][0] <= t + 1e-9:
            _, tc, tp, ty, img, dep = queue.pop(0)
            f = perceive(img, dep, prev_uv)
            if f is None:
                n_lost += 1
                prev_uv = None
                continue
            n_meas += 1
            prev_uv = np.array([f["u"], f["v"]])
            pw, aw, th_ = world_meas(f, tp, ty)
            if tp[2] > 0.12:
                thick = th_ if thick is None else 0.7 * thick + 0.3 * th_
            if mode == "ibvs":
                R = np.array([[np.cos(ty), -np.sin(ty)], [np.sin(ty), np.cos(ty)]])
                last_off = (R @ np.array(img_to_cam(f["u"], f["v"], f["z_mid"])), wrap_pi2(-f["th"]))
            else:
                if kf is None:
                    kf = KF(pw, tc)
                else:
                    kf.update(pw, tc if mode == "ibvs_ff_lat" else t)
                if yaw_est is None:
                    yaw_est, yaw_t = aw, tc
                else:
                    dtm = max(tc - yaw_t, 1e-3)
                    innov = wrap_pi2(aw - (yaw_est + yaw_rate * dtm))
                    yaw_est = yaw_est + yaw_rate * dtm + 0.5 * innov
                    yaw_rate += 0.2 * innov / dtm
                    yaw_t = tc
        # --- control ---
        if mode == "open_loop":
            tgt = p_ol[:2] + np.array([V_NOM * t, 0])
            tgt_yaw = a_ol
            v_ff = np.array([V_NOM, 0])
        elif mode == "ibvs":
            if last_off is None:
                tgt, tgt_yaw, v_ff = tool[:2], yaw, np.zeros(2)
            else:
                tgt, tgt_yaw, v_ff = tool[:2] + last_off[0], yaw + last_off[1], np.zeros(2)
                last_off = (np.zeros(2), 0.0) if False else last_off
        else:
            if kf is None:
                tgt, tgt_yaw, v_ff = tool[:2], yaw, np.zeros(2)
            else:
                s = kf.at(t)
                tgt, v_ff = s[:2], s[2:]
                tgt_yaw = yaw_est + yaw_rate * ((t - yaw_t) if mode == "ibvs_ff_lat" else 0)
        e = tgt - tool[:2]
        eyaw = wrap_pi2(tgt_yaw - yaw)
        v_cmd = np.r_[v_ff + GAIN * e, 0.0]
        w_cmd = GAIN_YAW * eyaw
        if mode == "ibvs" and last_off is not None:
            last_off = (last_off[0] - (vel[:2]) * DT, last_off[1] - wyaw * DT)  # dead-reckon own motion only
        if np.linalg.norm(e) < 0.006 and abs(eyaw) < np.deg2rad(5):
            settled += DT
        else:
            settled = 0
        if (settled > 0.15 or t > max_wait) and thick is not None:
            descending = True
        if descending:
            v_cmd[2] = -DESC_V
        # arm dynamics: lag + accel/vel limits
        dv = (v_cmd - vel) * DT / TAU
        dv = dv * min(1, AMAX * DT / (np.linalg.norm(dv) + 1e-12))
        vel = vel + dv
        sp = np.linalg.norm(vel)
        vel = vel * min(1, VMAX / (sp + 1e-12))
        wyaw = np.clip(w_cmd, -WMAX, WMAX)
        tool = tool + vel * DT
        yaw = yaw + wyaw * DT
        t += DT
        if on_step is not None:
            on_step(t, sc, tool.copy(), yaw)
        z_grasp = (thick if thick is not None else 0.02) - 0.008
        if descending and tool[2] <= z_grasp + 0.0 + 0.0 or tool[2] < 0.0:
            p, a = piece_state(0, t)
            exy = np.linalg.norm(p[:2] - tool[:2])
            eyw = abs(wrap_pi2(a - yaw))
            ez = (p[2] * 2 - 0.008) - tool[2]  # true thickness (2*c) vs grasp height
            return dict(
                success=bool(exy < 0.008 and eyw < np.deg2rad(8)),
                exy=exy,
                eyaw=np.rad2deg(eyw),
                ez=ez,
                t=t,
                forced=bool(settled <= 0.15 and not descending),
                n_meas=n_meas,
                n_lost=n_lost,
                v_true=v_true,
            )
    return dict(success=False, reason="timeout", n_meas=n_meas, n_lost=n_lost)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    sc = Scene()
    for mode in ["open_loop", "ibvs", "ibvs_ff", "ibvs_ff_lat"]:
        r = [episode(mode, rng, scene=sc) for _ in range(10)]
        print(mode, np.mean([x["success"] for x in r]), [round(x.get("exy", -1) * 1000, 1) for x in r])
