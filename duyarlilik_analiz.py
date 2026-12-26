"""Duyarlilik analizi: esit kutle, akim siniri, frekans, iletkenlik carpani, tel dolulugu, ferrit.

Once duyarlilik_femm.py calistirilmis olmali. Kullanim: python duyarlilik_analiz.py
"""
import json
import math
import os

import numpy as np
import torch

import dynamics2 as D
import params as P

DUY = os.path.join(P.BASE, "tablolar_duyarlilik")
I_LIM = P.J_MAX * math.pi * P.D_WIRE ** 2 / 4
OUT = {}


def lattice():
    return torch.cartesian_prod(*[torch.linspace(0, 1, n) for n in P.GRID_SHAPE])


def row(r, i):
    return dict(lc=P.LC_GRID[int(r["lci_gercek"][i])], N=int(r["n_turns"][i]), d0=float(r["d0"][i]) * 1e3,
                tc=float(r["t_cut"][i]) * 1e3, eta=100 * float(r["eta"][i]), v=float(r["v_exit"][i]),
                ipk=float(r["i_pk"][i]), skor=float(r["score"][i]))


def best(bank, volts, lc=None):
    """Izgaranin en iyisi: (skora gore, akim sinirini asmayanlar icinde verime gore)."""
    z = lattice()
    lci, n, d0, tc = D.decode(z)
    if lc is not None:                       # tek bobin boylu tablo
        m = lci == P.LC_GRID.index(lc)
        z, lci, n, d0, tc = z[m], lci[m], n[m], d0[m], tc[m]
    with torch.no_grad():
        r = D.simulate(bank, lci * 0 if lc is not None else lci, n, torch.full((len(z),), volts), d0, tc)
    r["score"] = D.score(r)
    r.update(n_turns=n, d0=d0, t_cut=tc, lci_gercek=lci)
    ok = (r["i_pk"] <= I_LIM) & (r["u_pk"] <= P.U_MAX)
    e = torch.where(ok, r["eta"], torch.full_like(r["eta"], -1.0))
    return row(r, int(r["score"].argmax())), row(r, int(e.argmax()))


def with_mass(bank, mass):
    bank.mass = mass
    return bank


def load(name, lc):
    p = os.path.join(DUY, name + ".npz")
    return dict(np.load(p if os.path.exists(p) else P.table_path(name, lc)))


def bank_from(tables, lc, mtype):
    """dynamics2.TableBank'i tek bobin boyu ve verilen (x,u,F,Lambda,q) tablosuyla kurar."""
    old = D.assemble
    D.assemble = lambda *_a, **_k: tables
    try:
        return D.TableBank(mtype, lcs=[lc])
    finally:
        D.assemble = old


def eddy_tables(ac, ref, dc, freq):
    """dynamics2.assemble ile ayni duzeltme. Cozum yalnizca sigma*f carpimina baglidir;
    bu yuzden ac tablosu, ayni sigma*f degerini veren baska bir (sigma, f) icin de kullanilir."""
    fr, us = ref["F"], dc["us"]
    big = np.abs(fr) > 0.02 * np.abs(fr).max()
    kf = np.where(big, ac["F"] / np.where(big, fr, 1.0), 1.0).clip(0.0, 1.2)
    lr = ref["LAM_re"]
    kl = np.where(lr > 0, ac["LAM_re"] / np.where(lr > 0, lr, 1.0), 1.0).clip(0.2, 1.2)
    kl[:, 0], kf[:, 0] = kl[:, 1], kf[:, 1]
    q = (2 * np.pi * freq * (np.abs(ac["LAM_im"]) - np.abs(ref["LAM_im"])) / np.where(us > 0, us, 1.0)).clip(min=0)
    q[:, 0] = q[:, 1]
    x, f = D._mirror(dc["xs"], dc["F"] * kf, -1.0)
    _, lam = D._mirror(dc["xs"], dc["LAM_re"] * kl, 1.0)
    _, q = D._mirror(dc["xs"], q, 1.0)
    return x, us, f, lam, q


def main():
    vol = math.pi * (P.RP_MM * 1e-3) ** 2 * P.LP_MM * 1e-3
    m_solid = P.RHO["solid"] * vol
    banks = {t: D.TableBank(t) for t in P.TYPES}
    banks["slot_esit"] = with_mass(D.TableBank("slot"), m_solid)
    OUT["tipler"] = {f"{t}_{v:.0f}": dict(zip(("skor", "sinir"), best(b, v))) for t, b in banks.items() for v in P.VOLTS}

    # --- frekans ve iletkenlik carpani (lc = 30 mm) ---
    lc = 30.0
    dc, ref = load("dc_steel", lc), load("ac_ref", lc)
    s_tab = {0.2: "ac_slot", 0.4: "ac_slot_100Hz", 0.76: "ac_slot_190Hz",      # s = (sigma/sigma0)*(f/50 Hz)
             1.0: "ac_solid", 2.0: "ac_solid_100Hz", 3.8: "ac_solid_190Hz"}
    OUT["iletkenlik"] = []
    for freq in (50.0, 100.0, 190.0):
        for s, name in s_tab.items():
            k = s * 50.0 / freq
            if k > 1.0001:
                continue
            tb = eddy_tables(load(name, lc), ref, dc, freq)
            for v in P.VOLTS:
                a, b = best(with_mass(bank_from(tb, lc, "solid"), m_solid), v, lc)
                OUT["iletkenlik"].append(dict(f=freq, carpan=k, V=v, kutle="esit", **{"skor": a, "sinir": b}))
                if abs(k - 0.2) < 1e-6:
                    a, b = best(with_mass(bank_from(tb, lc, "slot"), 0.92 * m_solid), v, lc)
                    OUT["iletkenlik"].append(dict(f=freq, carpan=k, V=v, kutle="0.92", **{"skor": a, "sinir": b}))

    # --- tel dolulugu ve ferrit (lc = 35 mm) ---
    lc = 35.0
    cases = [("wire", "wire_f0.6", 0.6 * 7850), ("wire", "wire_f0.7", 0.7 * 7850), ("wire", "dc_wire", 0.8 * 7850),
             ("wire", "wire_f0.9", 0.9 * 7850), ("ferrite", "ferrite_Bs0.35", 4800), ("ferrite", "dc_ferrite", 4800),
             ("ferrite", "ferrite_Bs0.55", 4800), ("ferrite", "ferrite_mu1000", 4800)]
    OUT["malzeme"] = []
    for t, name, rho in cases:
        d = load(name, lc)
        x, f = D._mirror(d["xs"], d["F"], -1.0)
        _, lam = D._mirror(d["xs"], d["LAM_re"], 1.0)
        for v in P.VOLTS:
            a, b = best(with_mass(bank_from((x, d["us"], f, lam, np.zeros_like(f)), lc, t), rho * vol), v, lc)
            OUT["malzeme"].append(dict(tablo=name, V=v, skor=a, sinir=b))
    json.dump(OUT, open(os.path.join(P.OUT_DIR, "duyarlilik.json"), "w"), indent=1)

    print("\nTIP / GERILIM: skora gore en iyi | akim sinirini asmayan en iyi")
    for k, d in OUT["tipler"].items():
        a, b = d["skor"], d["sinir"]
        print(f"{k:13s} eta={a['eta']:.3f} skor={a['skor']:.3f} I={a['ipk']:.2f} lc={a['lc']:.0f} N={a['N']} | "
              f"eta={b['eta']:.3f} v={b['v']:.3f} I={b['ipk']:.2f} lc={b['lc']:.0f} N={b['N']} d0={b['d0']:.1f} tc={b['tc']:.1f}")
    print("\nILETKENLIK CARPANI (lc=30)")
    for d in OUT["iletkenlik"]:
        print(f"f={d['f']:.0f} carpan={d['carpan']:.3f} V={d['V']:.0f} m={d['kutle']} skor={d['skor']['skor']:.3f} eta={d['skor']['eta']:.3f} sinir_ici={d['sinir']['eta']:.3f}")
    print("\nMALZEME (lc=35)")
    for d in OUT["malzeme"]:
        print(f"{d['tablo']:15s} V={d['V']:.0f} skor={d['skor']['skor']:.3f} eta={d['skor']['eta']:.3f} v={d['skor']['v']:.2f} I={d['skor']['ipk']:.1f} sinir_ici={d['sinir']['eta']:.3f}")


if __name__ == "__main__":
    main()
