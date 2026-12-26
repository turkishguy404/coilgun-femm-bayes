"""FEMM tablolarini uretir (devam edilebilir). Kullanim: python tablolar.py --lc 20 25 30"""
import argparse
import os
import time

import numpy as np

import femm2 as F2
import params as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lc", type=float, nargs="+", default=list(P.LC_GRID))
    ap.add_argument("--sets", nargs="+", default=list(P.SETS))
    args = ap.parse_args()
    os.makedirs(P.TABLE_DIR, exist_ok=True)
    femm = F2.open_femm(True)
    tmp = F2.tmp_name()
    t_all = time.time()
    for lc in args.lc:
        for name in args.sets:
            path = P.table_path(name, lc)
            if os.path.exists(path):
                continue
            t0 = time.time()
            xs, us, f, lam = F2.build_set(femm, lc, name, tmp, log=lambda s: print(s, flush=True))
            np.savez(path, xs=xs, us=us, F=f, LAM_re=lam.real, LAM_im=lam.imag,
                     seconds=time.time() - t0, solves=(len(xs) * (len(us) - 1)))
            print(f"TAMAM {name} lc={lc:.0f} ({time.time() - t0:.0f} s)", flush=True)
    try:
        femm.closefemm()
    except Exception:
        pass
    print(f"BITTI toplam {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
