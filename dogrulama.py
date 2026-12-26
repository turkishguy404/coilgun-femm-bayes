"""Model dogrulama: Wheeler, ag yakinsamasi, simetri, frekans duyarliligi."""
import json
import os

import numpy as np

import femm2 as F2
import params as P

os.makedirs(P.OUT_DIR, exist_ok=True)
femm = F2.open_femm(True)
tmp = F2.tmp_name()
ince = P.MESH["ince"]
out = {}

rows = []
for lc in (20.0, 30.0, 40.0, 50.0):
    n = round(P.n_max(lc))
    u = 200.0
    _, lam, _ = F2.solve_point(femm, lc, 0.0, u, "steel", 0.0, 0.0, ince, tmp, with_proj=False)
    l_femm = n ** 2 * lam.real / u * 1e6
    a, b, c = 0.5 * (P.RI_MM + P.RO_MM) / 25.4, lc / 25.4, (P.RO_MM - P.RI_MM) / 25.4
    l_w = 0.8 * a * a * n * n / (6 * a + 9 * b + 10 * c)
    rows.append(dict(lc=lc, N=n, L_femm_uH=l_femm, L_wheeler_uH=l_w, fark_pct=abs(l_femm - l_w) / l_w * 100))
    print(rows[-1], flush=True)
out["wheeler"] = rows

lc, xc, u = 30.0, -12.5, 10000.0
n = round(P.n_max(lc))
mrows = []
for name, mesh in P.MESH.items():
    f, lam, nodes = F2.solve_point(femm, lc, xc, u, "steel", 0.0, 0.0, mesh, tmp, want_nodes=True)
    mrows.append(dict(ag=name, mesh_mm=mesh, dugum=nodes, F_N=f, L_uH=n ** 2 * lam.real / u * 1e6))
    print(mrows[-1], flush=True)
out["ag"] = mrows

sym = []
for x in (-12.5, 12.5):
    f, lam, _ = F2.solve_point(femm, lc, x, u, "steel", 0.0, 0.0, ince, tmp)
    sym.append(dict(x=x, F_N=f, L_uH=n ** 2 * lam.real / u * 1e6))
    print(sym[-1], flush=True)
out["simetri"] = sym

fr = []
f_dc, lam_dc, _ = F2.solve_point(femm, lc, xc, u, "steel", 0.0, 0.0, P.MESH[P.PROD_MESH], tmp)
for fq in (25.0, 50.0, 100.0):
    fr_, lr, _ = F2.solve_point(femm, lc, xc, u, "steel", 0.0, fq, P.MESH[P.PROD_MESH], tmp)
    fs_, ls, _ = F2.solve_point(femm, lc, xc, u, "steel", P.SIGMA_STEEL, fq, P.MESH[P.PROD_MESH], tmp)
    fr.append(dict(f_Hz=fq, F_ref=fr_, F_solid=fs_, kF=fs_ / fr_, kL=ls.real / lr.real,
                   q=2 * np.pi * fq * (abs(ls.imag) - abs(lr.imag)) / u, F_dc=f_dc))
    print(fr[-1], flush=True)
out["frekans"] = fr
json.dump(out, open(os.path.join(P.OUT_DIR, "dogrulama.json"), "w"), indent=1)
try:
    femm.closefemm()
except Exception:
    pass
print("BITTI", flush=True)
