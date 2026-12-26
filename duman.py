"""FEMM duman testi: her malzeme kumesinden bir nokta, AC cozum, dugum sayisi, bitmap, paralel calisma."""
import sys
import time

import femm2 as F2
import params as P

tag = sys.argv[1] if len(sys.argv) > 1 else "A"
femm = F2.open_femm(True)
tmp = F2.tmp_name()
lc, xc, u = 30.0, -15.0, 4800.0
mesh = P.MESH[P.PROD_MESH]
for name, (kind, sigma, freq) in P.SETS.items():
    t = time.time()
    f, lam, nodes = F2.solve_point(femm, lc, xc, u, kind, sigma, freq, mesh, tmp, want_nodes=True)
    print(f"[{tag}] {name:10s} F={f:+9.4f} N  lam={lam.real:.4e}{lam.imag:+.3e}j Wb  dugum={nodes}  {time.time() - t:.1f} s", flush=True)
if tag == "A":
    import os
    os.makedirs(P.OUT_DIR, exist_ok=True)
    femm.closefemm()
    femm = F2.open_femm(False)
    F2.build_model(femm, 40.0, -12.0, 20000.0, "steel", 0.0, 0.0, True, mesh)
    femm.mi_zoomnatural()
    p1 = os.path.join(P.OUT_DIR, "sekil1_model.bmp").replace("\\", "/")
    femm.mi_savebitmap(p1)
    femm.mi_saveas(tmp)
    femm.mi_analyze(0)
    femm.mi_loadsolution()
    femm.mo_showdensityplot(1, 0, 2.2, 0.0, "bmag")
    femm.mo_zoom(0, -50, 45, 50)
    p2 = os.path.join(P.OUT_DIR, "sekil4_akiyogunlugu.bmp").replace("\\", "/")
    femm.mo_savebitmap(p2)
    print("bitmap:", p1, p2, flush=True)
try:
    femm.closefemm()
except Exception:
    pass
print(f"[{tag}] BITTI", flush=True)
