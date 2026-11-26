"""Model training / validation helpers."""
import numpy as np
import polars as pl
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import GroupKFold

from features import DAY, ts

NON_FEATURES = {"uid", "T", "y", "n_future", "active_fut", "is_test", "obs_days", "ds_first"}
COUNT_ALL = None  # filled lazily


def prepare(df: pl.DataFrame) -> pl.DataFrame:
    """Convert full-history counts into per-day rates (history length differs between
    training cutoffs and the test cutoff) and add a capped history length."""
    od = pl.col("obs_days")
    cols = [c for c in df.columns if c.endswith("_all") and (c.startswith("c_") or c.startswith("gw_") or c in
            ("n_all", "haz_all", "len_all", "adays_all", "nsess_all", "err404_all"))]
    df = df.with_columns([(pl.col(c) / od).alias(c) for c in cols if not c.startswith("r_")])
    df = df.with_columns(od.clip(upper_bound=28).alias("obs28"))
    # window counts normalised by available history inside the window
    for W in (14, 28):
        df = df.with_columns((pl.col(f"n_{W}") / pl.min_horizontal(od, pl.lit(float(W)))).alias(f"rn_{W}"),
                             (pl.col(f"haz_{W}") / pl.min_horizontal(od, pl.lit(float(W)))).alias(f"rhaz_{W}"))
    return df


def feature_list(df: pl.DataFrame, drop=()):
    return [c for c in df.columns if c not in NON_FEATURES and c not in drop]


LGB_PARAMS = dict(
    objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=200,
    feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
    verbose=-1, n_jobs=22, seed=0,
)


def fit_lgb(Xtr, ytr, Xva=None, yva=None, params=None, rounds=3000, es=200, cat=None):
    p = dict(LGB_PARAMS)
    if params:
        p.update(params)
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=cat or "auto", free_raw_data=False)
    if Xva is not None:
        dva = lgb.Dataset(Xva, yva, reference=dtr, categorical_feature=cat or "auto")
        m = lgb.train(p, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(es, verbose=False)])
    else:
        m = lgb.train(p, dtr, rounds)
    return m


def temporal_holdout(df, feats, val_T=None, params=None, rounds=3000, cat=None, train_filter=None):
    """Train on cutoffs whose label window ends at/before val_T, evaluate at val_T."""
    val_T = val_T or ts(2018, 11, 10)
    tr = df.filter(pl.col("T") + 10 * DAY <= val_T)
    if train_filter is not None:
        tr = tr.filter(train_filter)
    va = df.filter(pl.col("T") == val_T)
    m = fit_lgb(tr.select(feats).to_pandas(), tr["y"].to_numpy(), va.select(feats).to_pandas(), va["y"].to_numpy(),
                params=params, rounds=rounds, cat=cat)
    p = m.predict(va.select(feats).to_pandas(), num_iteration=m.best_iteration)
    return roc_auc_score(va["y"].to_numpy(), p), m.best_iteration, m, p


def grouped_cv(df, feats, n_splits=5, eval_T=None, params=None, rounds=3000, cat=None, seed=0, return_models=False):
    """GroupKFold by user over all cutoffs; early-stop and score on held-out users' rows at eval_T."""
    eval_T = eval_T or ts(2018, 11, 10)
    uids = df["uid"].to_numpy()
    # shuffle groups deterministically
    rng = np.random.RandomState(seed)
    uu = np.unique(uids)
    perm = dict(zip(uu, rng.permutation(len(uu)) % n_splits))
    fold = np.array([perm[u] for u in uids])
    X = df.select(feats).to_pandas()
    y = df["y"].to_numpy()
    is_eval = (df["T"].to_numpy() == eval_T)
    oof = np.full(len(df), np.nan)
    iters, models = [], []
    for k in range(n_splits):
        trm, vam = fold != k, (fold == k) & is_eval
        m = fit_lgb(X[trm], y[trm], X[vam], y[vam], params=params, rounds=rounds, cat=cat)
        oof[vam] = m.predict(X[vam], num_iteration=m.best_iteration)
        iters.append(m.best_iteration)
        if return_models:
            models.append(m)
    auc = roc_auc_score(y[is_eval], oof[is_eval])
    out = dict(auc=auc, iters=iters, oof=oof[is_eval], y=y[is_eval], uid=uids[is_eval])
    if return_models:
        out["models"] = models
    return out
