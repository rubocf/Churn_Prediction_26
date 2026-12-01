import numpy as np, polars as pl
from evalkit import ROOT
from prep import build_tables
from features import TEST_CUTOFF
from theory import session_table
from segments import count_matrix, fit_mixture, posteriors, session_stats, fit_mixture2, posteriors2
ev, us = build_tables(); uids = us["uid"].to_numpy()
dc = pl.read_parquet(ROOT / "work_none" / "daily_counts.parquet")
S = session_table(ev)
true = pl.read_parquet(ROOT / "work" / "users.parquet").sort("uid")["chunk"].to_numpy()
X = count_matrix(dc, TEST_CUTOFF, uids); K, N = session_stats(S, TEST_CUTOFF, uids)
def purity(z, m=None):
    m = np.ones(len(z), bool) if m is None else m
    ct = np.zeros((4, 4), int); np.add.at(ct, (z[m], true[m]), 1); return ct.max(1).sum() / ct.sum()
ev_n = X.sum(1)
pi, th = fit_mixture(X, 4); z1 = posteriors(X, pi, th).argmax(1)
pi, th, q = fit_mixture2(X, K, N, 4); z2 = posteriors2(X, K, N, pi, th, q).argmax(1)
print("mean session length per component (free, paid):", np.round(1 / q, 1).tolist())
for lo, hi in ((0, 50), (50, 200), (200, 1000), (1000, 1e9), (0, 1e9)):
    m = (ev_n >= lo) & (ev_n < hi)
    print(f"events [{lo},{hi}) n={m.sum():5d}  pages-only purity {purity(z1, m):.3f}   pages+session-length {purity(z2, m):.3f}")
