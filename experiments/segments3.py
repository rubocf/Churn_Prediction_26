"""Behavioural segments v3: mixture of first-order Markov chains over pages (by level, with session START/END states)
plus a multinomial over session start hour.

Only ordinary event columns are used (page, level, sessionId, ts). Each block of the feature vector is its own
multinomial: one block per (level, previous page) row of the transition matrix, and one block for the start hours.
Counts for a cutoff T use only events before T; a session counts as ended if its last event is more than one hour
before T.
"""
import numpy as np
import polars as pl
from scipy.special import logsumexp

from prep import PAGES
from features import DATA_START, DAY

P = len(PAGES)
START, END = P, P + 1
P2 = P + 2                       # destination states: pages + END (START is never a destination)
D_TR = 2 * (P + 1) * P2          # (level, prev in pages+START) x dest
D = D_TR + 24


def block_ids():
    b = np.empty(D, dtype=np.int64)
    b[:D_TR] = np.arange(D_TR) // P2
    b[D_TR:] = D_TR // P2         # hour block
    return b


BLOCKS = block_ids()


class Counter:
    def __init__(self, ev: pl.DataFrame, uids):
        self.uids = np.asarray(uids)
        self.pos = {u: i for i, u in enumerate(self.uids)}
        e = ev.select(["uid", "t", "sess", "paid", pl.col("page").to_physical().cast(pl.Int64).alias("pc")])
        e = e.with_columns(pl.col("pc").shift(1).over(["uid", "sess"]).fill_null(START).alias("prev"),
                           ((pl.col("t") - DATA_START) // DAY).alias("day"))
        self.tr = (e.group_by(["uid", "day", "paid", "prev", "pc"]).len()
                   .with_columns(((pl.col("paid").cast(pl.Int64) * (P + 1) + pl.col("prev")) * P2 + pl.col("pc")).alias("col")))
        self.ss = e.group_by(["uid", "sess"]).agg(
            pl.col("t").min().alias("st"), pl.col("t").max().alias("tmax"),
            pl.col("pc").last().alias("last_pc"), pl.col("paid").last().alias("last_paid"))
        self.ss = self.ss.with_columns(
            ((pl.col("last_paid").cast(pl.Int64) * (P + 1) + pl.col("last_pc")) * P2 + END).alias("end_col"),
            (D_TR + (pl.col("st") % DAY) // 3600).alias("hour_col"))

    def _add(self, X, uid, col, n):
        ix = np.array([self.pos.get(u, -1) for u in uid])
        ok = ix >= 0
        np.add.at(X, (ix[ok], col[ok]), n[ok])

    def matrix(self, T):
        dT = (T - DATA_START) // DAY
        X = np.zeros((len(self.uids), D))
        g = self.tr.filter(pl.col("day") < dT).group_by(["uid", "col"]).agg(pl.col("len").sum())
        self._add(X, g["uid"].to_numpy(), g["col"].to_numpy(), g["len"].to_numpy())
        en = self.ss.filter(pl.col("tmax") < T - 3600).group_by(["uid", "end_col"]).len()
        self._add(X, en["uid"].to_numpy(), en["end_col"].to_numpy(), en["len"].to_numpy())
        hr = self.ss.filter(pl.col("st") < T).group_by(["uid", "hour_col"]).len()
        self._add(X, hr["uid"].to_numpy(), hr["hour_col"].to_numpy(), hr["len"].to_numpy())
        return X


def _mstep(R, X, alpha=0.1):
    pi = R.mean(0) + 1e-12
    th = R.T @ X + alpha
    sums = np.zeros((th.shape[0], BLOCKS.max() + 1))
    for k in range(th.shape[0]):
        sums[k] = np.bincount(BLOCKS, weights=th[k], minlength=BLOCKS.max() + 1)
    th = th / sums[:, BLOCKS]
    return pi, np.log(th)


def fit(X, K=4, n_init=6, iters=300, min_events=200, seed=0, init=None):
    m = X[:, :D_TR].sum(1) >= min_events
    Xf = X[m]
    rng = np.random.RandomState(seed)
    best = None
    for r in range(1 if init is not None else n_init):
        pi, lth = init if init is not None else _mstep(rng.dirichlet(np.ones(K), size=len(Xf)), Xf)
        for _ in range(iters):
            L = Xf @ lth.T + np.log(pi)
            ll = logsumexp(L, axis=1)
            R = np.exp(L - ll[:, None])
            pi2, lth = _mstep(R, Xf)
            done = np.abs(pi2 - pi).max() < 1e-7
            pi = pi2
            if done:
                break
        if best is None or ll.sum() > best[0]:
            best = (ll.sum(), pi, lth)
    _, pi, lth = best
    if init is None:
        o = np.argsort(-pi)
        pi, lth = pi[o], lth[o]
    return pi, lth


def posteriors(X, pi, lth):
    L = X @ lth.T + np.log(pi)
    return np.exp(L - logsumexp(L, axis=1, keepdims=True))
