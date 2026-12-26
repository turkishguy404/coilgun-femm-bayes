"""Turevlenebilir toplu (batch) kapasitor-bobin-mermi simulasyonu + tablo bankasi."""
import math

import numpy as np
import torch
from scipy.interpolate import RectBivariateSpline

import params as P

torch.set_default_dtype(torch.float64)
NXD, NSD = 300, 120


# ---------- Table assembly ----------
def _mirror(xh, a, parity):
    x = np.concatenate([xh[:-1], -xh[::-1]])
    v = np.concatenate([a[:-1], parity * a[::-1]], axis=0)
    return x, v


def assemble(mtype, lc, mock=False):
    ld = lambda n: np.load(P.table_path(n, lc, mock))
    dc = ld({"solid": "dc_steel", "slot": "dc_steel", "wire": "dc_wire", "ferrite": "dc_ferrite"}[mtype])
    xh, us = dc["xs"], dc["us"]
    f, lam = dc["F"].copy(), dc["LAM_re"].copy()
    q = np.zeros_like(f)
    if mtype in ("solid", "slot"):
        ac = ld("ac_solid" if mtype == "solid" else "ac_slot")
        ref = ld("ac_ref")
        fr = ref["F"]
        big = np.abs(fr) > 0.02 * np.abs(fr).max()
        kf = np.where(big, ac["F"] / np.where(big, fr, 1.0), 1.0).clip(0.0, 1.2)
        lr = ref["LAM_re"]
        kl = np.where(lr > 0, ac["LAM_re"] / np.where(lr > 0, lr, 1.0), 1.0).clip(0.2, 1.2)
        kl[:, 0] = kl[:, 1]
        kf[:, 0] = kf[:, 1]
        f, lam = f * kf, lam * kl
        uu = np.where(us > 0, us, 1.0)[None, :]
        q = (2 * np.pi * P.F_AC * (np.abs(ac["LAM_im"]) - np.abs(ref["LAM_im"])) / uu).clip(min=0)
        q[:, 0] = q[:, 1]
    x, f = _mirror(xh, f, -1.0)
    _, lam = _mirror(xh, lam, 1.0)
    _, q = _mirror(xh, q, 1.0)
    return x, us, f, lam, q


class TableBank:
    def __init__(self, mtype, mock=False, lcs=P.LC_GRID):
        self.mtype, self.lcs = mtype, list(lcs)
        tabs, x0, dx = [], [], []
        for lc in self.lcs:
            x, us, f, lam, q = assemble(mtype, lc, mock)
            sF = RectBivariateSpline(x, us, f, kx=3, ky=3)
            sL = RectBivariateSpline(x, us, lam, kx=3, ky=3)
            sQ = RectBivariateSpline(x, us, q, kx=3, ky=3)
            xd = np.linspace(x[0], x[-1], NXD) * 1e-3
            xm = xd * 1e3
            ud = P.U_MAX * np.linspace(0, 1, NSD) ** 2
            w = np.clip((x[-1] - xm) / 5.0, 0, 1)[:, None]
            fd = sF(xm, ud) * w
            lx = sL(xm, ud, dx=1) * 1e3 * w            # Wb per m
            lu = np.maximum(sL(xm, ud, dy=1), 1e-10)
            qd = np.maximum(sQ(xm, ud), 0.0)
            tabs.append(np.stack([fd, lx, lu, qd]))
            x0.append(xd[0])
            dx.append(xd[1] - xd[0])
        self.flat = torch.tensor(np.stack(tabs)).reshape(len(self.lcs), 4, NXD * NSD)
        self.x0, self.dx = torch.tensor(x0), torch.tensor(dx)
        self.lc_m = torch.tensor(self.lcs) * 1e-3
        self.mass = P.RHO[mtype] * math.pi * (P.RP_MM * 1e-3) ** 2 * P.LP_MM * 1e-3

    def eval(self, lci, x, u):
        fx = ((x - self.x0[lci]) / self.dx[lci]).clamp(0, NXD - 1 - 1e-6)
        s = torch.sqrt((u / P.U_MAX).clamp(min=1e-12))
        fs = (s * (NSD - 1)).clamp(0, NSD - 1 - 1e-6)
        ix, iy = fx.floor().long(), fs.floor().long()
        tx, ty = (fx - ix)[:, None], (fs - iy)[:, None]
        g = lambda a, b: self.flat[lci, :, a * NSD + b]
        out = (g(ix, iy) * (1 - tx) + g(ix + 1, iy) * tx) * (1 - ty) + \
              (g(ix, iy + 1) * (1 - tx) + g(ix + 1, iy + 1) * tx) * ty
        return out[:, 0], out[:, 1], out[:, 2], out[:, 3]


# ---------- Simulation ----------
def simulate(bank, lci, n_turns, v0, d0, t_cut, record=False):
    lc = bank.lc_m[lci]
    lp = P.LP_MM * 1e-3
    res = P.RHO_CU * n_turns * 2 * math.pi * (0.5 * (P.RI_MM + P.RO_MM) * 1e-3) / (math.pi * P.D_WIRE ** 2 / 4) + P.R_EXTRA
    m, cf, dt = bank.mass, P.C_FARAD, P.DT
    i = torch.zeros_like(v0)
    vc = v0.clone()
    v = torch.zeros_like(v0)
    x = -lc / 2 + d0 - lp / 2
    i_pk = torch.zeros_like(v0)
    hist = []

    def f(t, i, vc, v, x):
        u = n_turns * i.clamp(min=0)
        F, lx, lu, q = bank.eval(lci, x, u)
        gate = torch.sigmoid((t_cut - t) / P.TAU_GATE) * torch.sigmoid(vc / 0.5)
        di = (vc * gate - (res + n_turns ** 2 * q) * i - n_turns * lx * v) / (n_turns ** 2 * lu)
        return di, -i * gate / cf, F / m, v

    for k in range(P.N_STEPS):
        t = k * dt
        k1 = f(t, i, vc, v, x)
        k2 = f(t + dt / 2, i + dt / 2 * k1[0], vc + dt / 2 * k1[1], v + dt / 2 * k1[2], x + dt / 2 * k1[3])
        k3 = f(t + dt / 2, i + dt / 2 * k2[0], vc + dt / 2 * k2[1], v + dt / 2 * k2[2], x + dt / 2 * k2[3])
        k4 = f(t + dt, i + dt * k3[0], vc + dt * k3[1], v + dt * k3[2], x + dt * k3[3])
        i = (i + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])).clamp(min=0)
        vc = vc + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        v = v + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        x = x + dt / 6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        i_pk = torch.maximum(i_pk, i)
        if record:
            hist.append(torch.stack([i, vc, v, x]).detach().clone())
    ke = 0.5 * m * v ** 2
    e0 = 0.5 * cf * v0 ** 2
    out = dict(eta=ke / e0, v_exit=v, ke=ke, e0=e0, i_pk=i_pk, u_pk=n_turns * i_pk, vc_end=vc, r_ohm=res)
    if record:
        out["hist"] = torch.stack(hist)
    return out


def score(r):
    i_lim = P.J_MAX * math.pi * P.D_WIRE ** 2 / 4
    pen = torch.relu(r["i_pk"] / i_lim - 1) + torch.relu(r["u_pk"] / P.U_MAX - 1)
    return 100 * r["eta"] - 20 * pen


# ---------- Search-space decoding ----------
def decode(z):
    """z [B,4] in [0,1] -> lc index, turns, d0 (m), t_cut (s)."""
    n_lc = len(P.LC_GRID)
    lci = torch.round(z[:, 0] * (n_lc - 1)).long()
    lc_mm = torch.tensor(P.LC_GRID)[lci]
    nmax = P.FILL * (lc_mm * 1e-3) * ((P.RO_MM - P.RI_MM) * 1e-3) / (P.D_WIRE + P.INS) ** 2
    n_turns = torch.round((P.N_FRAC[0] + (P.N_FRAC[1] - P.N_FRAC[0]) * z[:, 1]) * nmax)
    d0 = (P.D0_MIN_MM + z[:, 2] * (lc_mm / 2 - P.D0_MIN_MM)) * 1e-3
    t_cut = (P.TCUT_MS[0] + z[:, 3] * (P.TCUT_MS[1] - P.TCUT_MS[0])) * 1e-3
    return lci, n_turns, d0, t_cut


def evaluate(bank, z, volts, chunk=1500, record=False):
    zs = z if torch.is_tensor(z) else torch.tensor(z)
    outs = []
    with torch.no_grad():
        for a in range(0, len(zs), chunk):
            zc = zs[a:a + chunk]
            lci, n, d0, tc = decode(zc)
            v0 = torch.full((len(zc),), float(volts)) if np.isscalar(volts) else volts[a:a + chunk]
            r = simulate(bank, lci, n, v0, d0, tc, record=record)
            r["score"] = score(r)
            r["n_turns"], r["lci"], r["d0"], r["t_cut"] = n, lci, d0, tc
            outs.append(r)
    if len(outs) == 1:
        return outs[0]
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0] if k != "hist"}
