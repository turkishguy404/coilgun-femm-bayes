"""Sekil 8: girdap akimi frekansinin kuvvete ve 40 V verimine etkisi."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import params as P

plt.rcParams.update({"font.family": "serif", "font.size": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False})
T = json.load(open(os.path.join(P.BASE, "tablolar_duyarlilik", "testler.json")))["frekans"]
R = json.load(open(os.path.join(P.OUT_DIR, "duyarlilik.json")))
C = {"solid": "#1f4e79", "slot": "#c55a11", "wire": "#548235"}
virgul = lambda n: FuncFormatter(lambda v, _: f"{v:.{n}f}".replace(".", ","))
fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.3), layout="constrained")

for m in ("solid", "slot"):
    for u, ls, mk in ((4800.0, "--", "s"), (10000.0, "-", "o")):
        d = [r for r in T if r["mermi"] == m and r["u"] == u]
        a.plot([r["f_Hz"] for r in d], [r["kF"] for r in d], ls=ls, marker=mk, ms=4, color=C[m],
               label=f"{P.TYPE_NAMES[m]}, u = {u:,.0f}".replace(",0", " 0").replace(",8", " 8"))
a.set_xlabel("Frekans (Hz)"); a.set_ylabel("Kuvvet oranı k$_F$ (σ = 0'a göre)")
a.set_xlim(0, 210); a.set_ylim(0.78, 1.01); a.yaxis.set_major_formatter(virgul(2))
a.set_title("(a) Tek noktada kuvvet", loc="left", fontsize=9)

def eta(kutle, k):
    return [next(r["skor"]["eta"] for r in R["iletkenlik"] if r["f"] == f and r["V"] == 40 and r["kutle"] == kutle
                 and abs(r["carpan"] - k) < 1e-6) for f in (50.0, 100.0, 190.0)]

F = (50, 100, 190)
b.plot(F, eta("0.92", 0.2), "-", marker="o", ms=4, color=C["slot"], label="Yarıklı çelik (0,92 kütle)")
b.plot(F, eta("esit", 0.2), "--", marker="^", ms=4, color=C["slot"], label="Yarıklı çelik (eşit kütle)")
w = next(r["skor"]["eta"] for r in R["malzeme"] if r["tablo"] == "dc_wire" and r["V"] == 40)
b.plot((0, 210), (w, w), ":", color=C["wire"], lw=1.5, label="Tel demeti (σ ≈ 0)")
b.plot(F, eta("esit", 1.0), "-", marker="s", ms=4, color=C["solid"], label="Masif çelik")
b.set_xlabel("Çözüm frekansı (Hz)"); b.set_ylabel("En iyi verim, 40 V (%)")
b.set_xlim(0, 210); b.set_ylim(4, 7.2); b.yaxis.set_major_formatter(virgul(1))
b.set_title("(b) 40 V'ta en iyi verim", loc="left", fontsize=9)
for x in (a, b):
    x.grid(alpha=.3)
    x.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=1)
fig.savefig(os.path.join(P.OUT_DIR, "sekil8_frekans.png"), dpi=300)
print(w, eta("0.92", 0.2), eta("esit", 0.2), eta("esit", 1.0))
