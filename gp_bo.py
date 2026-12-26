"""Saf PyTorch Gaussian Process (Matern 5/2, ARD) + Expected Improvement."""
import math
import torch

torch.set_default_dtype(torch.float64)


def matern52(a, b, ls, sf2):
    d = torch.cdist(a / ls, b / ls)
    s5 = math.sqrt(5.0) * d
    return sf2 * (1 + s5 + 5.0 / 3.0 * d ** 2) * torch.exp(-s5)


class GP:
    def __init__(self, x, y):
        self.x = x
        self.mu = y.mean()
        self.sd = y.std().clamp(min=1e-9) if len(y) > 1 else torch.tensor(1.0)
        self.y = (y - self.mu) / self.sd
        d = x.shape[1]
        self.log_ls = torch.full((d,), math.log(0.4), requires_grad=True)
        self.log_sf2 = torch.tensor(0.0, requires_grad=True)
        self.log_sn2 = torch.tensor(math.log(1e-3), requires_grad=True)

    def _k(self, a, b):
        return matern52(a, b, self.log_ls.exp(), self.log_sf2.exp())

    def fit(self, iters=200, lr=0.05):
        opt = torch.optim.Adam([self.log_ls, self.log_sf2, self.log_sn2], lr=lr)
        eye = torch.eye(len(self.x))
        for _ in range(iters):
            opt.zero_grad()
            k = self._k(self.x, self.x) + (self.log_sn2.exp() + 1e-6) * eye
            chol = torch.linalg.cholesky(k)
            alpha = torch.cholesky_solve(self.y[:, None], chol)
            nll = 0.5 * (self.y[:, None] * alpha).sum() + torch.log(torch.diagonal(chol)).sum()
            nll = nll + 0.05 * ((self.log_ls - math.log(0.4)) ** 2).sum()
            nll.backward()
            opt.step()
            with torch.no_grad():
                self.log_ls.clamp_(math.log(0.05), math.log(3.0))
                self.log_sn2.clamp_(math.log(1e-6), math.log(0.5))
        with torch.no_grad():
            k = self._k(self.x, self.x) + (self.log_sn2.exp() + 1e-6) * eye
            self.chol = torch.linalg.cholesky(k)
            self.alpha = torch.cholesky_solve(self.y[:, None], self.chol)
        return self

    @torch.no_grad()
    def predict(self, xs):
        ks = self._k(xs, self.x)
        mean = (ks @ self.alpha).squeeze(-1)
        v = torch.linalg.solve_triangular(self.chol, ks.T, upper=False)
        var = (self.log_sf2.exp() - (v ** 2).sum(0)).clamp(min=1e-12)
        return mean, var.sqrt()

    def lengthscales(self):
        return self.log_ls.exp().detach()


def expected_improvement(mean, std, best, xi=0.01):
    z = (mean - best - xi) / std
    n = torch.distributions.Normal(0.0, 1.0)
    return (mean - best - xi) * n.cdf(z) + std * torch.exp(n.log_prob(z))


def propose(gp, x_obs, y_obs, n_sobol=4096, n_local=2048, seed=0, min_dist=0.02):
    d = x_obs.shape[1]
    sob = torch.quasirandom.SobolEngine(d, scramble=True, seed=seed)
    cand = [sob.draw(n_sobol)]
    gen = torch.Generator().manual_seed(seed)
    top = y_obs.topk(min(3, len(y_obs))).indices
    for t in top:
        c = x_obs[t] + torch.randn(n_local // 3, d, generator=gen) * 0.08
        cand.append(c.clamp(0, 1))
    cand = torch.cat(cand)
    mean, std = gp.predict(cand)
    best = (y_obs.max() - gp.mu) / gp.sd
    ei = expected_improvement(mean, std, best)
    dist = torch.cdist(cand, x_obs).min(1).values
    ei = torch.where(dist > min_dist, ei, torch.full_like(ei, -1.0))
    k = ei.argmax()
    return cand[k], ei[k].item()
