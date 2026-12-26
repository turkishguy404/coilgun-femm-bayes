"""FEMM (pyfemm) tarafi: malzemeler, model, cozum, tablo uretimi."""
import os
import tempfile
import time

import numpy as np

import params as P

MU0 = 4e-7 * np.pi
STEEL_BH = [  # (B [T], H [A/m]) - FEMM kutuphanesindeki 1010 celik
    (0, 0), (0.211862, 79.577472), (0.265665, 100.182101), (0.332377, 126.121793),
    (0.414377, 158.77793), (0.513811, 199.889571), (0.631899, 251.646061),
    (0.767784, 316.80362), (0.917018, 398.832128), (1.070353, 502.099901),
    (1.214255, 632.106325), (1.334637, 795.774715), (1.422981, 1001.821011),
    (1.480634, 1261.217929), (1.517214, 1587.779301), (1.544515, 1998.89571),
    (1.571296, 2516.460605), (1.602049, 3168.036204), (1.638404, 3988.321282),
    (1.68049, 5020.999013), (1.727311, 6321.06325), (1.776659, 7957.747155),
    (1.825401, 10018.210114), (1.870557, 12612.179293), (1.910809, 15877.79301),
    (1.947222, 19988.957103), (1.982328, 25164.606052), (2.018252, 31680.362037),
    (2.055398, 39883.212823), (2.092545, 50209.990127), (2.128095, 63210.632497),
    (2.161612, 79577.471546), (2.194644, 100182.101136), (2.230339, 126121.792926),
    (2.272386, 158777.930096), (2.324282, 199889.57103), (2.389356, 251646.060522),
    (2.471238, 316803.62037),
]


def bh_points(kind):
    if kind == "steel":
        return STEEL_BH
    if kind == "wire":
        f = P.WIRE_FILL
        return [(f * b + (1 - f) * MU0 * h, h) for b, h in STEEL_BH]
    if kind == "ferrite":
        hs = [0, 40, 80, 120, 160, 250, 400, 800, 2000, 5000, 20000, 100000, 400000]
        return [(P.FERRITE_BS * np.tanh(MU0 * P.FERRITE_MUR * h / P.FERRITE_BS) + MU0 * h, h) for h in hs]
    raise ValueError(kind)


def add_materials(femm, kind, sigma):
    femm.mi_getmaterial("Air")
    femm.mi_addmaterial("Proj", 1, 1, 0, 0, float(sigma), 0, 0, 1, 0, 0, 0, 0, 0)
    for b, h in bh_points(kind):
        femm.mi_addbhpoint("Proj", float(b), float(h))


def build_model(femm, lc, xc, u, kind, sigma, freq, with_proj=True, mesh=(1.0, 2.0)):
    ri, ro, rp, lp = P.RI_MM, P.RO_MM, P.RP_MM, P.LP_MM
    femm.newdocument(0)
    femm.mi_probdef(float(freq), "millimeters", "axi", 1e-6, 0, 30)
    if with_proj:
        add_materials(femm, kind, sigma)
    else:
        femm.mi_getmaterial("Air")
    femm.mi_addcircprop("coil", float(u), 1)
    femm.mi_drawrectangle(ri, -lc / 2, ro, lc / 2)
    if with_proj:
        femm.mi_drawrectangle(0, xc - lp / 2, rp, xc + lp / 2)
    zext = lc / 2 + lp + 15
    femm.mi_makeABC(5, 1.8 * zext, 0, 0, 0)

    def label(x, y, mat, auto, size, circ, grp, turns):
        femm.mi_addblocklabel(x, y)
        femm.mi_selectlabel(x, y)
        femm.mi_setblockprop(mat, auto, size, circ, 0, grp, turns)
        femm.mi_clearselected()

    label(0.5 * (ri + ro), 0, "Air", 0, mesh[1], "coil", 2, 1)
    if with_proj:
        label(rp / 2, xc, "Proj", 0, mesh[0], "<None>", 1, 0)
    label(ro + 6, 0, "Air", 1, 0, "<None>", 0, 0)


def solve(femm, tmp, with_proj=True, want_nodes=False):
    femm.mi_saveas(tmp)
    femm.mi_analyze(1)
    femm.mi_loadsolution()
    fz = 0.0
    if with_proj:
        femm.mo_groupselectblock(1)
        fz = femm.mo_blockintegral(19)
        femm.mo_clearblock()
    props = femm.mo_getcircuitproperties("coil")
    nodes = -1
    if want_nodes:
        try:
            nodes = int(femm.mo_numnodes())
        except Exception:
            nodes = -1
    femm.mo_close()
    return float(np.real(fz)), complex(props[2]), nodes


def tmp_name():
    return os.path.join(tempfile.gettempdir(), f"cg2_{os.getpid()}.fem").replace("\\", "/")


def open_femm(hide=True):
    import femm
    femm.openfemm(1 if hide else 0)
    return femm


def solve_point(femm, lc, xc, u, kind, sigma, freq, mesh, tmp, with_proj=True, want_nodes=False, tries=3):
    last = None
    for _ in range(tries):
        try:
            build_model(femm, lc, xc, u, kind, sigma, freq, with_proj, mesh)
            return solve(femm, tmp, with_proj, want_nodes)
        except Exception as e:
            last = e
            try:
                femm.closefemm()
            except Exception:
                pass
            time.sleep(1.0)
            femm.openfemm(1)
    raise RuntimeError(f"FEMM hata lc={lc} x={xc} u={u}: {last}")


def axes(lc):
    big_l = 0.5 * (lc + P.LP_MM)
    xs_half = np.linspace(-(big_l + 15.0), 0.0, P.X_HALF_N)
    us = P.U_MAX * (np.arange(P.U_N) / (P.U_N - 1)) ** 2
    return xs_half, us


def build_set(femm, lc, setname, tmp, log=print):
    kind, sigma, freq = P.SETS[setname]
    xs, us = axes(lc)
    f = np.zeros((len(xs), len(us)))
    lam = np.zeros((len(xs), len(us)), dtype=complex)
    mesh = P.MESH[P.PROD_MESH]
    for ix, xc in enumerate(xs):
        for iu in range(1, len(us)):
            f[ix, iu], lam[ix, iu], _ = solve_point(femm, lc, xc, us[iu], kind, sigma, freq, mesh, tmp)
        log(f"      {setname} lc={lc:.0f} konum {ix + 1}/{len(xs)}")
    f[-1, :] = 0.0
    return xs, us, f, lam
