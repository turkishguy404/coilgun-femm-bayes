"""Optimizer comparison for one projectile type: python analiz_bo.py TYPE [--v 30|40|50] [--mock]"""
import json
import os
import sys
import time

import numpy as np
import torch

import dynamics2 as D
import params as P
from gp_bo import GP, propose

t = sys.argv[1]
MOCK = "--mock" in sys.argv
OUT = os.path.join(P.OUT_DIR, "mock" if MOCK else "")
os.makedirs(OUT, exist_ok=True)
VOLT_ARG = float(sys.argv[sys.argv.index("--v") + 1]) if "--v" in sys.argv else 40.0
SEEDS, BUDGET, N_INIT, V = 10, 80, 12, VOLT_ARG
TAG = "" if V == 40.0 else f"_{V:.0f}V"
bank = D.TableBank(t, mock=MOCK)
g = [torch.linspace(0, 1, n) for n in P.GRID_SHAPE]
zg = torch.cartesian_prod(*g)
best = float(D.evaluate(bank, zg, V)["score"].max())
thr = 0.95 * best


def first_hit(run):
    h = np.nonzero(run >= thr)[0]
    return int(h[0]) + 1 if len(h) else None


# random: all seeds at once
t0 = time.time()
rand_runs = []
for s in range(SEEDS):
    gen = torch.Generator().manual_seed(s)
    sc = D.evaluate(bank, torch.rand(BUDGET, 4, generator=gen), V)["score"]
    rand_runs.append(torch.cummax(sc, 0).values.numpy())
t_rand = time.time() - t0

# Bayes: seeds advance in lock-step so the expensive simulation is batched
t0 = time.time()
xs, ys = [], []
for s in range(SEEDS):
    gen = torch.Generator().manual_seed(s)
    x = torch.rand(N_INIT, 4, generator=gen)
    xs.append(x)
    ys.append(D.evaluate(bank, x, V)["score"])
for k in range(N_INIT, BUDGET):
    new = []
    for s in range(SEEDS):
        gp = GP(xs[s], ys[s])
        gp.fit(iters=50)
        zn, _ = propose(gp, xs[s], ys[s], n_sobol=2048, n_local=900, seed=s * 1000 + k)
        new.append(zn)
    zn = torch.stack(new)
    yn = D.evaluate(bank, zn, V)["score"]
    for s in range(SEEDS):
        xs[s] = torch.cat([xs[s], zn[s][None]])
        ys[s] = torch.cat([ys[s], yn[s][None]])
    if k % 10 == 0:
        print(t, "adım", k, flush=True)
bayes_runs = [torch.cummax(y, 0).values.numpy() for y in ys]
t_bayes = time.time() - t0


def summ(runs, sec):
    runs = np.array(runs)
    hits = [first_hit(r) for r in runs]
    ok = [h for h in hits if h is not None]
    return dict(best_mean=float(runs[:, -1].mean()), best_std=float(runs[:, -1].std()),
                evals_mean=float(np.mean(ok)) if ok else None, evals_std=float(np.std(ok)) if ok else None,
                success=f"{len(ok)}/{SEEDS}", seconds=sec)


res = dict(grid_best=best, grid_evals=int(zg.shape[0]), thr=thr, budget=BUDGET, rastgele=summ(rand_runs, t_rand),
           bayes=summ(bayes_runs, t_bayes))
json.dump(res, open(os.path.join(OUT, f"bo_{t}{TAG}.json"), "w"), indent=1)
np.savez(os.path.join(OUT, f"bo_{t}{TAG}.npz"), rastgele=np.array(rand_runs), bayes=np.array(bayes_runs))
print(t, res, flush=True)
