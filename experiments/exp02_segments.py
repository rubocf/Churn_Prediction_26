"""Can behaviour alone recover the simulation segments? Fit at the test cutoff, compare with the true chunk."""
import numpy as np
import polars as pl
from evalkit import ROOT
from prep import build_tables
from features import TEST_CUTOFF
from segments import daily_counts, count_matrix, fit_mixture, posteriors

ev, us = build_tables()
dc = daily_counts(ev)
dc.write_parquet(ROOT / "work_none" / "daily_counts.parquet")
uids = us["uid"].to_numpy()
X = count_matrix(dc, TEST_CUTOFF, uids)
true = pl.read_parquet(ROOT / "work" / "users.parquet").sort("uid")["chunk"].to_numpy()
for K in (3, 4, 5, 6):
    pi, th = fit_mixture(X, K=K)
    Pz = posteriors(X, pi, th)
    z = Pz.argmax(1)
    tab = pd = None
    ct = np.zeros((K, 4), int)
    np.add.at(ct, (z, true), 1)
    purity = ct.max(1).sum() / ct.sum()
    print(f"K={K}: pi={np.round(pi,3)}  purity vs true chunk {purity:.3f}")
    print(ct)
    for lo in (0, 50, 200, 1000):
        m = X.sum(1) >= lo
        c2 = np.zeros((K, 4), int); np.add.at(c2, (z[m], true[m]), 1)
        print(f"   users with >= {lo:4d} events: n={m.sum():5d} purity {c2.max(1).sum()/c2.sum():.3f}")
