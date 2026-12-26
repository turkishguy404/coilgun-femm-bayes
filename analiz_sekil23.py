"""Sekil 2 (lambda->L) ve Sekil 3 (kuvvet): lc=40 mm, mermi tipleri, birkac amper-sarim duzeyi."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dynamics2 as D
import params as P

MOCK = "--mock" in sys.argv
OUT = os.path.join(P.OUT_DIR, "mock" if MOCK else "")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9})
cols = {"solid": "#1f4e79", "slot": "#c55a11", "wire": "#548235", "ferrite": "#7f6000"}
lc = 40.0
N = round(P.n_max(lc))
levels = [3000.0, 12000.0, 30000.0]
ls = ["-", "--", ":"]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
for t in P.TYPES:
    x, us, f, lam, q = D.assemble(t, lc, MOCK)
    from scipy.interpolate import RectBivariateSpline
    sF = RectBivariateSpline(x, us, f); sL = RectBivariateSpline(x, us, lam)
    xx = np.linspace(x[0], x[-1], 400)
    for u, l in zip(levels, ls):
        axs[0].plot(xx, N ** 2 * sL(xx, [u])[:, 0] / u * 1e6, l, color=cols[t])
        axs[1].plot(xx, sF(xx, [u])[:, 0], l, color=cols[t])
axs[0].set_ylabel("Etkin endüktans L = N²λ₁/u (µH)"); axs[1].set_ylabel("Kuvvet (N)")
for a in axs:
    a.set_xlabel("Mermi konumu (mm)"); a.grid(alpha=.3)
h = [plt.Line2D([], [], color=cols[t], label=P.TYPE_NAMES[t]) for t in P.TYPES] + \
    [plt.Line2D([], [], color="k", ls=l, label=f"u={int(u/1000)}k A·sarım") for u, l in zip(levels, ls)]
axs[0].legend(handles=h, frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "sekil2_3_profil.png"), dpi=220)
print("ok")
