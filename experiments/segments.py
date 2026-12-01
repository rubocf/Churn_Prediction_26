"""Behavioural segments: a mixture of multinomials over each user's page counts (split by free/paid level).

The simulator runs that make up the data use different page-transition settings, so users from different runs have
different page mixes. A K-component mixture fitted by EM on page counts (no index, no labels) recovers these segments.
Posterior P(segment | events before T) is computed for every pseudo-cutoff T.
"""
import numpy as np
import polars as pl
from scipy.special import logsumexp

from prep import PAGES

COUNT_PAGES = [p for p in PAGES if p not in ("Cancel", "Cancellation Confirmation")]
NP = len(COUNT_PAGES)


def daily_counts(ev):
    """uid, day, paid, page-code counts."""
    from features import DATA_START, DAY
    return (ev.filter(pl.col("page").cast(pl.String).is_in(COUNT_PAGES))
            .with_columns(((pl.col("t") - DATA_START) // DAY).alias("day"),
                          pl.col("page").cast(pl.String).replace_strict({p: i for i, p in enumerate(COUNT_PAGES)}, return_dtype=pl.Int32).alias("pc"))
            .group_by(["uid", "day", "paid", "pc"]).len())


def count_matrix(dc, T, uids):
    """users x (2 levels * NP pages) counts from days strictly before cutoff day (cutoffs are at midnight)."""
    from features import DATA_START, DAY
    dT = (T - DATA_START) // DAY
    g = dc.filter(pl.col("day") < dT).group_by(["uid", "paid", "pc"]).agg(pl.col("len").sum())
    pos = {u: i for i, u in enumerate(uids)}
    X = np.zeros((len(uids), 2 * NP))
    u, l, pc, n = (g[c].to_numpy() for c in ("uid", "paid", "pc", "len"))
    ix = np.array([pos.get(x, -1) for x in u])
    ok = ix >= 0
    np.add.at(X, (ix[ok], l[ok].astype(int) * NP + pc[ok]), n[ok])
    return X


def fit_mixture(X, K=4, n_init=8, iters=300, seed=0, min_events=200):
    """EM for a mixture of multinomials; level blocks are separate multinomials sharing the component."""
    Xf = X[X.sum(1) >= min_events]
    rng = np.random.RandomState(seed)
    best = None
    for r in range(n_init):
        R = rng.dirichlet(np.ones(K), size=len(Xf))
        for _ in range(iters):
            pi = R.mean(0) + 1e-12
            theta = R.T @ Xf + 0.5
            for b in range(2):
                sl = slice(b * NP, (b + 1) * NP)
                theta[:, sl] /= theta[:, sl].sum(1, keepdims=True)
            L = Xf @ np.log(theta).T + np.log(pi)
            ll = logsumexp(L, axis=1)
            Rn = np.exp(L - ll[:, None])
            if np.abs(Rn - R).max() < 1e-6:
                R = Rn
                break
            R = Rn
        tot = ll.sum()
        if best is None or tot > best[0]:
            best = (tot, pi, theta)
    _, pi, theta = best
    order = np.argsort(-pi)          # deterministic component labels: biggest first
    return pi[order], theta[order]


def posteriors(X, pi, theta):
    L = X @ np.log(theta).T + np.log(pi)
    return np.exp(L - logsumexp(L, axis=1, keepdims=True))


# ---------------------------------------------------------------------------------------------------------------
# v2: page counts + session lengths (geometric per component x level)
# ---------------------------------------------------------------------------------------------------------------
def session_stats(S, T, uids):
    """users x 2 (free, paid): number of finished sessions and their total events, sessions ended before T."""
    s = S.filter(pl.col("s_end") < T).group_by(["uid", "s_paid"]).agg(pl.len().alias("k"), pl.col("s_n").sum().alias("n"))
    pos = {u: i for i, u in enumerate(uids)}
    K = np.zeros((len(uids), 2)); N = np.zeros((len(uids), 2))
    ix = np.array([pos.get(x, -1) for x in s["uid"].to_numpy()]); ok = ix >= 0
    lv = s["s_paid"].to_numpy().astype(int)
    K[ix[ok], lv[ok]] = s["k"].to_numpy()[ok]
    N[ix[ok], lv[ok]] = s["n"].to_numpy()[ok]
    return K, N


def _loglik(X, K, N, pi, theta, q):
    # q[k, l] = P(session ends after any given event) at level l -> geometric length
    return X @ np.log(theta).T + K @ np.log(q).T + (N - K) @ np.log1p(-q).T + np.log(pi)


def _mstep(R, X, K, N):
    pi = R.mean(0) + 1e-12
    theta = R.T @ X + 0.5
    for b in range(2):
        sl = slice(b * NP, (b + 1) * NP)
        theta[:, sl] /= theta[:, sl].sum(1, keepdims=True)
    q = (R.T @ K + 1) / (R.T @ N + 50)
    return pi, theta, q


def fit_mixture2(X, K, N, Kc=4, n_init=8, iters=300, seed=0, min_events=200, init=None):
    m = X.sum(1) >= min_events
    Xf, Kf, Nf = X[m], K[m], N[m]
    rng = np.random.RandomState(seed)
    best = None
    starts = [None] if init is not None else range(n_init)
    for _ in starts:
        if init is None:
            R = rng.dirichlet(np.ones(Kc), size=len(Xf))
            pi, theta, q = _mstep(R, Xf, Kf, Nf)
        else:
            pi, theta, q = init
        for _ in range(iters):
            L = _loglik(Xf, Kf, Nf, pi, theta, q)
            ll = logsumexp(L, axis=1)
            R = np.exp(L - ll[:, None])
            pi2, theta2, q2 = _mstep(R, Xf, Kf, Nf)
            done = np.abs(pi2 - pi).max() < 1e-7
            pi, theta, q = pi2, theta2, q2
            if done:
                break
        tot = ll.sum()
        if best is None or tot > best[0]:
            best = (tot, pi, theta, q)
    _, pi, theta, q = best
    if init is None:
        o = np.argsort(-pi)
        pi, theta, q = pi[o], theta[o], q[o]
    return pi, theta, q


def posteriors2(X, K, N, pi, theta, q):
    L = _loglik(X, K, N, pi, theta, q)
    return np.exp(L - logsumexp(L, axis=1, keepdims=True))
