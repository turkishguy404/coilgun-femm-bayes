"""Duyarlilik icin ek FEMM cozumleri. Kullanim: python duyarlilik_femm.py A|B|C"""
import json
import os
import sys
import time

import numpy as np

import femm2 as F2
import params as P

OUT = os.path.join(P.BASE, "tablolar_duyarlilik")
S0 = P.SIGMA_STEEL
# ad: (bobin boyu, malzeme, sigma, frekans, degisen sabitler)
TABLES = {
    "ac_solid_100Hz": (30.0, "steel", S0, 100.0, {}),
    "ac_slot_100Hz": (30.0, "steel", S0 * 0.2, 100.0, {}),
    "ac_solid_190Hz": (30.0, "steel", S0, 190.0, {}),
    "ac_slot_190Hz": (30.0, "steel", S0 * 0.2, 190.0, {}),
    "wire_f0.6": (35.0, "wire", 0.0, 0.0, {"WIRE_FILL": 0.6}),
    "wire_f0.7": (35.0, "wire", 0.0, 0.0, {"WIRE_FILL": 0.7}),
    "wire_f0.9": (35.0, "wire", 0.0, 0.0, {"WIRE_FILL": 0.9}),
    "ferrite_Bs0.35": (35.0, "ferrite", 0.0, 0.0, {"FERRITE_BS": 0.35}),
    "ferrite_Bs0.55": (35.0, "ferrite", 0.0, 0.0, {"FERRITE_BS": 0.55}),
    "ferrite_mu1000": (35.0, "ferrite", 0.0, 0.0, {"FERRITE_MUR": 1000.0}),
}
JOBS = {
    "A": ["TEST", "wire_f0.6", "wire_f0.7", "wire_f0.9"],
    "B": ["ac_solid_190Hz", "ac_slot_190Hz", "ferrite_Bs0.35"],
    "C": ["ac_solid_100Hz", "ac_slot_100Hz", "ferrite_Bs0.55", "ferrite_mu1000"],
}


def solve_air(femm, tmp, lc, xc, u, sigma, freq, mesh, air):
    """femm2.build_model ile ayni model; istenirse hava bolgesinin ag adimi elle verilir."""
    F2.build_model(femm, lc, xc, u, "steel", sigma, freq, True, mesh)
    if air:
        femm.mi_selectlabel(P.RO_MM + 6, 0)
        femm.mi_setblockprop("Air", 0, air, "<None>", 0, 0, 0)
        femm.mi_clearselected()
    return F2.solve(femm, tmp, True, True)


def tests(femm, tmp):
    lc = 30.0
    n = round(P.n_max(lc))
    out = {"ag": [], "frekans": []}
    for xc, u in ((-12.5, 10000.0), (-20.0, 19200.0)):
        for name, mesh, air in (("uretim", (1.0, 2.0), None), ("hava 2 mm", (1.0, 2.0), 2.0),
                                ("hava 1 mm", (0.5, 1.0), 1.0), ("hava 0,5 mm", (0.25, 0.5), 0.5)):
            t = time.time()
            f, lam, nodes = solve_air(femm, tmp, lc, xc, u, 0.0, 0.0, mesh, air)
            out["ag"].append(dict(x=xc, u=u, ag=name, mesh=mesh, hava=air, dugum=nodes, F_N=f,
                                  L_uH=n ** 2 * lam.real / u * 1e6, s=time.time() - t))
            print(out["ag"][-1], flush=True)
    for u in (4800.0, 10000.0, 30000.0):
        xc = -12.5
        fr, lr, _ = F2.solve_point(femm, lc, xc, u, "steel", 0.0, 50.0, P.MESH[P.PROD_MESH], tmp)
        for kind, sig in (("solid", S0), ("slot", 0.2 * S0)):
            for fq in (25.0, 50.0, 100.0, 150.0, 190.0, 200.0):
                f, l, _ = F2.solve_point(femm, lc, xc, u, "steel", sig, fq, P.MESH[P.PROD_MESH], tmp)
                out["frekans"].append(dict(mermi=kind, u=u, f_Hz=fq, kF=f / fr, kL=l.real / lr.real,
                                           q=2 * np.pi * fq * (abs(l.imag) - abs(lr.imag)) / u))
                print(out["frekans"][-1], flush=True)
    json.dump(out, open(os.path.join(OUT, "testler.json"), "w"), indent=1)


def main(job):
    os.makedirs(OUT, exist_ok=True)
    femm = F2.open_femm(True)
    tmp = F2.tmp_name()
    for name in JOBS[job]:
        t0 = time.time()
        if name == "TEST":
            if not os.path.exists(os.path.join(OUT, "testler.json")):
                tests(femm, tmp)
            continue
        path = os.path.join(OUT, name + ".npz")
        if os.path.exists(path):
            continue
        lc, kind, sigma, freq, over = TABLES[name]
        old = {k: getattr(P, k) for k in over}
        for k, v in over.items():
            setattr(P, k, v)
        P.SETS[name] = (kind, sigma, freq)
        xs, us, f, lam = F2.build_set(femm, lc, name, tmp, log=lambda s: print(s, flush=True))
        for k, v in old.items():
            setattr(P, k, v)
        np.savez(path, xs=xs, us=us, F=f, LAM_re=lam.real, LAM_im=lam.imag, lc=lc, freq=freq, sigma=sigma)
        print(f"TAMAM {name} ({time.time() - t0:.0f} s)", flush=True)
    try:
        femm.closefemm()
    except Exception:
        pass
    print("BITTI", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
