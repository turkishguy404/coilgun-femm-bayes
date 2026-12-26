"""Analiz: Tablo 7-9, Sekil 2-7. Kullanim: python analiz.py [--mock]"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import dynamics2 as D
import params as P
from gp_bo import GP, propose

MOCK = "--mock" in sys.argv
OUT = os.path.join(P.OUT_DIR, "mock" if MOCK else "")
os.makedirs(OUT, exist_ok=True)
SEEDS, BUDGET, N_INIT = 10, 120, 12
plt.rcParams.update({"font.family": "serif", "font.size": 9})


def lattice():
    g = [torch.linspace(0, 1, n) for n in P.GRID_SHAPE]
    return torch.cartesian_prod(*g)


def grid_best(bank, v):
    z = lattice()
    r = D.evaluate(bank, z, v)
    i = int(r["score"].argmax())
    return z, r, i


def describe(r, i, z):
    return dict(lc=P.LC_GRID[int(r["lci"][i])], N=int(r["n_turns"][i]), d0_mm=float(r["d0"][i]) * 1e3,
                tcut_ms=float(r["t_cut"][i]) * 1e3, eta_pct=100 * float(r["eta"][i]), v=float(r["v_exit"][i]),
                ke_J=float(r["ke"][i]), e0_J=float(r["e0"][i]), ipk=float(r["i_pk"][i]),
                score=float(r["score"][i]), z=[float(x) for x in z[i]])


def run_random(bank, v, seed, thr):
    g = torch.Generator().manual_seed(seed)
    z = torch.rand(BUDGET, 4, generator=g)
    s = D.evaluate(bank, z, v)["score"]
    run = torch.cummax(s, 0).values
    hit = (run >= thr).nonzero()
    return run.numpy(), (int(hit[0]) + 1 if len(hit) else None)


def run_bayes(bank, v, seed, thr):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(N_INIT, 4, generator=g)
    y = D.evaluate(bank, x, v)["score"]
    while len(y) < BUDGET:
        gp = GP(x, y)
        gp.fit(iters=120)
        zn, _ = propose(gp, x, y, n_sobol=2048, n_local=900, seed=seed * 1000 + len(y))
        yn = D.evaluate(bank, zn[None], v)["score"]
        x, y = torch.cat([x, zn[None]]), torch.cat([y, yn])
    run = torch.cummax(y, 0).values
    hit = (run >= thr).nonzero()
    return run.numpy(), (int(hit[0]) + 1 if len(hit) else None)


banks = {t: D.TableBank(t, mock=MOCK) for t in P.TYPES}
res = {"tablo7": {}, "tablo9": {}, "tablo8": {}}
grids = {}
for t in P.TYPES:
    for v in P.VOLTS:
        z, r, i = grid_best(banks[t], v)
        grids[(t, v)] = (z, r, i)
        d = describe(r, i, z)
        res["tablo7"][f"{t}_{v:.0f}"] = d
        print(t, v, f"eta={d['eta_pct']:.2f}% v={d['v']:.2f} lc={d['lc']} N={d['N']} d0={d['d0_mm']:.1f} tc={d['tcut_ms']:.1f} ipk={d['ipk']:.1f}", flush=True)

# --- optimiser comparison (V=40), produced by analiz_bo.py ---
BUDGET = 80
curves = {}
for t in P.TYPES:
    res["tablo8"][t] = json.load(open(os.path.join(OUT, f"bo_{t}.json")))
    d = np.load(os.path.join(OUT, f"bo_{t}.npz"))
    curves[(t, "rastgele")], curves[(t, "bayes")] = d["rastgele"], d["bayes"]

# --- figures ---
cols = {"solid": "#1f4e79", "slot": "#c55a11", "wire": "#548235", "ferrite": "#7f6000"}
fig, ax = plt.subplots(figsize=(6.0, 3.4))
for t in P.TYPES:
    ax.plot(P.VOLTS, [res["tablo7"][f"{t}_{v:.0f}"]["eta_pct"] for v in P.VOLTS], "o-", color=cols[t], label=P.TYPE_NAMES[t])
ax.set_xlabel("Şarj gerilimi (V)"); ax.set_ylabel("En iyi verim η (%)"); ax.legend(frameon=False); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "sekil5_verim_gerilim.png"), dpi=220); plt.close(fig)

fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
for a, t in zip(axs, P.TYPES):
    for name, c in (("rastgele", "#888888"), ("bayes", cols[t])):
        c_ = curves[(t, name)]
        m, s = c_.mean(0), c_.std(0)
        a.plot(np.arange(1, BUDGET + 1), m, color=c, label=name)
        a.fill_between(np.arange(1, BUDGET + 1), m - s, m + s, color=c, alpha=.2)
    a.axhline(res["tablo8"][t]["grid_best"], color="k", ls="--", lw=.8)
    a.axhline(res["tablo8"][t]["thr"], color="k", ls=":", lw=.8)
    a.set_title(P.TYPE_NAMES[t], fontsize=8); a.set_xlabel("Değerlendirme")
axs[0].set_ylabel("En iyi skor"); axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "sekil6_yakinsama.png"), dpi=220); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0))
for t in P.TYPES:
    z, r, i = grids[(t, 40.0)]
    rr = D.evaluate(banks[t], z[i][None], 40.0, record=True)
    h = rr["hist"][:, :, 0].numpy()
    tt = np.arange(h.shape[0]) * P.DT * 1e3
    axs[0].plot(tt, h[:, 0], color=cols[t], label=P.TYPE_NAMES[t])
    axs[1].plot(tt, h[:, 2], color=cols[t])
axs[0].set_xlabel("Zaman (ms)"); axs[0].set_ylabel("Akım (A)"); axs[1].set_xlabel("Zaman (ms)"); axs[1].set_ylabel("Mermi hızı (m/s)")
axs[0].legend(frameon=False, fontsize=7)
for a in axs: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "sekil6_zaman.png"), dpi=220); plt.close(fig)

# eta vs lc at 40 V (best over others)
fig, ax = plt.subplots(figsize=(6.0, 3.2))
for t in P.TYPES:
    z, r, i = grids[(t, 40.0)]
    lci = r["lci"].numpy(); e = 100 * r["eta"].numpy()
    ax.plot(P.LC_GRID, [e[lci == k].max() for k in range(len(P.LC_GRID))], "o-", color=cols[t], label=P.TYPE_NAMES[t])
ax.set_xlabel("Bobin boyu (mm)"); ax.set_ylabel("En iyi verim (%)"); ax.legend(frameon=False); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "sekil7_verim_bobinboyu.png"), dpi=220); plt.close(fig)

for t in P.TYPES:
    res["tablo9"][t] = res["tablo7"][f"{t}_40"]
json.dump(res, open(os.path.join(OUT, "analiz.json"), "w"), indent=1)
print("BITTI")
