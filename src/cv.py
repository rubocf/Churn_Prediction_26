"""Grouped (by user) cross-validation producing out-of-fold predictions for every row."""
import numpy as np
import polars as pl
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from features import DAY, ts

EVAL_FROM = ts(2018, 10, 22)
LAST_T = ts(2018, 11, 10)


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fold_ids(uids, n_splits=5, seed=0):
    uu = np.unique(uids)
    rng = np.random.RandomState(seed)
    perm = dict(zip(uu, rng.permutation(len(uu)) % n_splits))
    return np.array([perm[u] for u in uids])


def per_cutoff_auc(T, y, p, from_T=EVAL_FROM):
    aucs = {}
    for t in np.unique(T):
        if t < from_T:
            continue
        m = T == t
        if y[m].sum() > 0:
            aucs[int(t)] = roc_auc_score(y[m], p[m])
    return aucs


def summarize(T, y, p, name=""):
    a = per_cutoff_auc(T, y, p)
    v = np.array(list(a.values()))
    last = a.get(LAST_T, np.nan)
    print(f"{name:40s} meanAUC(>=10-22) {v.mean():.4f}   AUC@11-10 {last:.4f}")
    return v.mean(), last


# test-selection rates of active non-churners per chunk (all window churners are in the test)
S0 = np.array([0.1753, 0.2111, 0.1640, 0.1442])   # final (shrunk) estimates, see selection.py / predict.py


def to_test_prob(r, chunk, s0=S0):
    """P(churn | x, active) -> P(churn | x, in test)."""
    return r / (r + s0[chunk] * (1 - r))


def summarize_w(T, y, p, chunk, name="", from_T=EVAL_FROM):
    """Plain and test-like weighted AUC (negatives weighted by the chunk's test sampling rate)."""
    a, aw = [], []
    for t in np.unique(T):
        if t < from_T:
            continue
        m = T == t
        a.append(roc_auc_score(y[m], p[m]))
        aw.append(roc_auc_score(y[m], p[m], sample_weight=np.where(y[m] == 1, 1.0, S0[chunk[m]])))
    a, aw = np.array(a), np.array(aw)
    print(f"{name:44s} AUC {a.mean():.4f} | test-like wAUC {aw.mean():.4f} (11-10: {aw[-1]:.4f})")
    return a.mean(), aw.mean()


def lgb_oof(df: pl.DataFrame, feats, params, init_col=None, n_splits=5, seed=0, rounds=5000, es=300,
            weight=None, verbose=False):
    X = df.select(feats).to_numpy().astype(np.float32)
    y = df["y"].to_numpy()
    T = df["T"].to_numpy()
    init = logit(df[init_col].to_numpy()) if init_col else None
    fold = fold_ids(df["uid"].to_numpy(), n_splits, seed)
    oof = np.zeros(len(df))
    iters = []
    for k in range(n_splits):
        trm, vam = fold != k, fold == k
        esm = vam & (T >= EVAL_FROM)
        dtr = lgb.Dataset(X[trm], y[trm], init_score=None if init is None else init[trm],
                          weight=None if weight is None else weight[trm], feature_name=list(feats), free_raw_data=False)
        dva = lgb.Dataset(X[esm], y[esm], init_score=None if init is None else init[esm], reference=dtr)
        m = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(es, verbose=False)])
        raw = m.predict(X[vam], num_iteration=m.best_iteration, raw_score=True)
        if init is not None:
            raw = raw + init[vam]
        oof[vam] = 1 / (1 + np.exp(-raw))
        iters.append(m.best_iteration)
    if verbose:
        print("   iters", iters)
    return oof, iters
