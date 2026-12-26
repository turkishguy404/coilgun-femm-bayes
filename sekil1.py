import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Arc
import params as P
plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, ax = plt.subplots(figsize=(5.6, 3.9))
lc, lp, ri, ro, rp = 40, P.LP_MM, P.RI_MM, P.RO_MM, P.RP_MM
x0 = -lc / 2 - lp / 2 + 5          # ornek konum: mermi bobinin girisinde
ax.add_patch(Arc((0, 0), 2 * 70, 2 * 62, theta1=-90, theta2=90, ls="--", color="gray", lw=1))
ax.add_patch(Rectangle((ri, -lc/2), ro-ri, lc, fc="#e8b06a", ec="k"))
ax.add_patch(Rectangle((0, x0 - lp/2), rp, lp, fc="#7fa6cf", ec="k"))
ax.axvline(0, color="k", ls="-.", lw=.7)
ax.annotate("Bobin\n(N tur, bakır)", xy=(ro, 8), xytext=(30, 12), arrowprops=dict(arrowstyle="->", lw=.6), fontsize=8)
ax.annotate("Mermi\n8×30 mm", xy=(rp, x0), xytext=(18, -42), arrowprops=dict(arrowstyle="->", lw=.6), fontsize=8)
ax.text(40, 48, "Hava bölgesi\n(açık sınır: 5 kabuklu ABC)", ha="center", fontsize=8)
ax.text(1, 56, "simetri ekseni (r = 0)", fontsize=8)
ax.annotate("", xy=(ro, lc/2+4), xytext=(ri, lc/2+4), arrowprops=dict(arrowstyle="<->", lw=.6))
ax.text((ri+ro)/2, lc/2+6, "r$_i$=5, r$_o$=15 mm", ha="center", fontsize=7)
ax.annotate("", xy=(ro+4, lc/2), xytext=(ro+4, -lc/2), arrowprops=dict(arrowstyle="<->", lw=.6))
ax.text(ro+5.5, -lc/2-4, "l$_c$ = 20–50 mm", fontsize=7)
ax.set_xlim(-6, 75); ax.set_ylim(-62, 64)
ax.set_xlabel("r (mm)"); ax.set_ylabel("z (mm)")
fig.tight_layout(); fig.savefig("sonuclar/sekil1_model_semasi.png", dpi=220)
