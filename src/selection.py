"""Estimate how the test set was sampled from the users alive at the test cutoff.

Model (validated in EDA): every user who churns in the label window is in the test set, and
active non-churners are included with probability s0[chunk]:
    P(test | x) = p(x) + s0[chunk] * (pa(x) - p(x))
with p = P(churn in window | x) and pa = P(active in window | x) from the theory model.
"""
import numpy as np
from scipy.optimize import minimize


def fit_s0(p, pa, chunk, is_test, s1=1.0, per_chunk=True):
    pa = np.maximum(pa, p + 1e-9)
    k = 4 if per_chunk else 1

    def nll(s0):
        s = s0[chunk] if per_chunk else np.full(len(p), s0[0])
        q = np.clip(s1 * p + s * (pa - p), 1e-9, 1 - 1e-9)
        return -(is_test * np.log(q) + (1 - is_test) * np.log(1 - q)).sum()

    r = minimize(nll, np.full(k, 0.18), method="L-BFGS-B", bounds=[(1e-3, 1.0)] * k)
    return r.x, r.fun


def bootstrap_s0(p, pa, chunk, is_test, n_boot=200, seed=0):
    """Parametric-free bootstrap over users (also resamples churn outcomes implicitly via is_test)."""
    rng = np.random.RandomState(seed)
    out = []
    n = len(p)
    for _ in range(n_boot):
        i = rng.randint(0, n, n)
        out.append(fit_s0(p[i], pa[i], chunk[i], is_test[i])[0])
    return np.array(out)


def shrink(s0, se, s0_global):
    """Empirical-Bayes shrinkage of per-chunk rates toward the global rate."""
    dev = s0 - s0_global
    tau2 = max(np.mean(dev ** 2 - se ** 2), 1e-6)
    w = tau2 / (tau2 + se ** 2)
    return s0_global + w * dev, w
