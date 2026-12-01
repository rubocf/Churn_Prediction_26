"""Mixture of first-order Markov chains over page transitions (within session, by level) vs page-count mixture."""
import numpy as np, polars as pl
from scipy.special import logsumexp
from evalkit import ROOT
from prep import build_tables, PAGES
from features import TEST_CUTOFF
from segments import count_matrix, fit_mixture, posteriors

ev, us = build_tables(); uids = us["uid"].to_numpy(); pos = {u: i for i, u in enumerate(uids)}
true = pl.read_parquet(ROOT / "work" / "users.parquet").sort("uid")["chunk"].to_numpy()
P = len(PAGES)
e = ev.filter(pl.col("t") < TEST_CUTOFF).with_columns(pl.col("page").to_physical().alias("pc"))
e = e.with_columns(pl.col("pc").shift(1).over(["uid", "sess"]).alias("prev"))
# transition counts (prev -> page) per level; session starts as a special "START" state
e = e.with_columns(pl.col("prev").fill_null(P).alias("prev"))
# add an END transition after the last event of each session finished before the cutoff
last = (e.group_by(["uid", "sess"]).agg(pl.col("pc").last().alias("prev"), pl.col("paid").last(), pl.col("t").max().alias("tmax"))
        .filter(pl.col("tmax") < TEST_CUTOFF - 3600).with_columns(pl.lit(P + 1).alias("pc")))
g = pl.concat([e.select(["uid", "paid", "prev", "pc"]).with_columns(pl.col("prev").cast(pl.Int64), pl.col("pc").cast(pl.Int64), pl.col("paid").cast(pl.Int64)),
               last.select(["uid", "paid", "prev", "pc"]).with_columns(pl.col("prev").cast(pl.Int64), pl.col("pc").cast(pl.Int64), pl.col("paid").cast(pl.Int64))]
              ).group_by(["uid", "paid", "prev", "pc"]).len()
P2 = P + 2
D = 2 * (P + 1) * P2
X = np.zeros((len(uids), D), dtype=np.float64)
ix = np.array([pos[u] for u in g["uid"].to_numpy()])
col = (g["paid"].to_numpy().astype(int) * (P + 1) + g["prev"].to_numpy().astype(int)) * P2 + g["pc"].to_numpy().astype(int)
np.add.at(X, (ix, col), g["len"].to_numpy())
nz = X.sum(0) > 0; X = X[:, nz]
blocks = (np.arange(D)[nz] // P2)          # each (level, prev) row is its own multinomial


def mstep(R, X):
    pi = R.mean(0) + 1e-12
    th = R.T @ X + 0.1
    for b in np.unique(blocks):
        m = blocks == b
        th[:, m] /= th[:, m].sum(1, keepdims=True)
    return pi, np.log(th)


def fit(X, K=4, n_init=6, iters=200, min_events=200, seed=0):
    m = X.sum(1) >= min_events; Xf = X[m]; rng = np.random.RandomState(seed); best = None
    for _ in range(n_init):
        pi, lth = mstep(rng.dirichlet(np.ones(K), size=len(Xf)), Xf)
        for _ in range(iters):
            L = Xf @ lth.T + np.log(pi); ll = logsumexp(L, axis=1); R = np.exp(L - ll[:, None])
            pi2, lth = mstep(R, Xf)
            if np.abs(pi2 - pi).max() < 1e-7: pi = pi2; break
            pi = pi2
        if best is None or ll.sum() > best[0]: best = (ll.sum(), pi, lth)
    return best[1], best[2]


def purity(z, m):
    ct = np.zeros((4, 4), int); np.add.at(ct, (z[m], true[m]), 1); return ct.max(1).sum() / ct.sum()


pi, lth = fit(X)
L = X @ lth.T + np.log(pi); zM = L.argmax(1)
dc = pl.read_parquet(ROOT / "work_none" / "daily_counts.parquet")
Xc = count_matrix(dc, TEST_CUTOFF, uids); pi1, th1 = fit_mixture(Xc, 4); zC = posteriors(Xc, pi1, th1).argmax(1)
n = Xc.sum(1)
for lo, hi in ((0, 50), (50, 200), (200, 1000), (1000, 1e9), (0, 1e9)):
    m = (n >= lo) & (n < hi)
    print(f"events [{lo},{hi}) n={m.sum():5d}  page counts {purity(zC, m):.3f}  Markov transitions {purity(zM, m):.3f}")
is_test = us["is_test"].to_numpy() == 1
print("TEST users: page counts %.3f  Markov %.3f" % (purity(zC, is_test), purity(zM, is_test)))
