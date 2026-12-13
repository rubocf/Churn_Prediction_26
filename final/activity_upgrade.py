"""Cross-fitted churn forecasts trained on lower-variance future-session targets."""

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from data import WORK
from evalh import EVAL_FROM
from theory import DAY, survival_table
from theory2 import chain_params


def future_sessions(train):
    p = WORK / "upgrade_future_sessions.parquet"
    if p.exists():
        data = pl.read_parquet(p)
        if data.select("uid", "T").equals(train.select("uid", "T")):
            return data["sessions"].to_numpy()
    s = (pl.scan_parquet(WORK / "events.parquet").select("uid", "sess", "t")
         .group_by("uid", "sess").agg(pl.col("t").min().alias("start"), pl.col("t").max().alias("end")).collect())
    counts = []
    for x in train.partition_by("T", maintain_order=True):
        t = x["T"][0]
        visible = s.filter((pl.col("end") >= t) & (pl.col("start") < t + 10 * DAY)).group_by("uid").len("sessions")
        counts.append(x.select("uid", "T").join(visible, on="uid", how="left", maintain_order="left"))
    result = pl.concat(counts)
    assert result["sessions"].null_count() == 0
    result.write_parquet(p)
    return result["sessions"].to_numpy()


def risk_labels(train, sessions):
    t, paid, run = [train[c].to_numpy() for c in ("T", "paid_now", "run")]
    result = np.empty(len(train))
    for cutoff in np.unique(t):
        for k, params in chain_params(cutoff).items():
            idx = (t == cutoff) & (run == k)
            n = sessions[idx]
            result[idx] = 1 - survival_table(*params, nmax=int(n.max()))[paid[idx], n]
    return np.clip(result, 0.00001, 0.95)


def activity_features(train, test, r, rt):
    columns = ["th_N", "th_E", "dsl", "paid_now", "run", *[f"p_run{k}" for k in range(4)]]
    other = ["nsess_7", "nsess_14", "nsess_28", "sess_dur_mean", "gap_mean_h", "gap_med_h", "gap_std_h",
             "gap_last_h", "ds_first"]
    lookups = pl.read_parquet(WORK / "train.parquet", columns=["uid", "T", *other])
    x = train.select("uid", "T", *columns).join(lookups, on=["uid", "T"], how="left", maintain_order="left")
    lookups = pl.read_parquet(WORK / "cut.parquet", columns=["uid", "T", *other])
    xt = test.select("uid", "T", *columns).join(lookups, on=["uid", "T"], how="left", maintain_order="left")
    both = pl.concat([x, xt]).with_columns(
        ((pl.col("th_N") + 1.5) / (pl.col("th_E") + 5.0)).alias("sessions_per_day"),
        pl.Series("theory", np.r_[r, rt]),
    ).drop("uid", "T")
    return np.ascontiguousarray(both.to_numpy(), dtype=np.float32)


def activity_models(train, test, r, rt, refine_hybrid=False, hybrid_only=False):
    X = activity_features(train, test, r, rt)
    proxy = risk_labels(train, future_sessions(train))
    y = train["y"].to_numpy()
    start = train["T"].to_numpy() >= EVAL_FROM - 6 * DAY
    predbase = np.r_[r, rt].clip(1e-6, 1 - 1e-6)
    offset = np.log(predbase / (1 - predbase))
    groups = train["uid"].to_numpy()
    folds = list(GroupKFold(n_splits=5).split(X[:len(train)], y, groups))
    output = {}
    equal = np.ones(len(y))
    configs = [("exposure_hybrid", 0.65 * proxy + 0.35 * y, equal, 100, 120, 7)]
    if refine_hybrid:
        _, group, counts = np.unique(groups, return_inverse=True, return_counts=True)
        user_weight = 1 / np.sqrt(counts[group])
        user_weight /= user_weight.mean()
        configs += [
            ("proxy_balanced", 0.50 * proxy + 0.50 * y, equal, 100, 120, 7),
            ("proxy_dominant", 0.80 * proxy + 0.20 * y, equal, 100, 120, 7),
            ("proxy_shallow", 0.65 * proxy + 0.35 * y, equal, 125, 120, 5),
            ("proxy_regularized", 0.65 * proxy + 0.35 * y, equal, 180, 90, 7),
            ("proxy_interactions", 0.65 * proxy + 0.35 * y, equal, 150, 120, 11),
            ("proxy_user_weighted", 0.65 * proxy + 0.35 * y, user_weight, 100, 120, 7),
        ]
    elif not hybrid_only:
        configs += [
            ("exposure_survival", proxy, np.where(y == 0, 1 / (1 - proxy), 0), 75, 120, 7),
            ("exposure_residual", y, equal, 150, 70, 7),
        ]

    for name, label, weight, penalty, rounds, leaves in configs:
        params = dict(objective="cross_entropy", learning_rate=0.035, num_leaves=leaves,
                      min_data_in_leaf=1400, lambda_l2=penalty, feature_fraction=0.85,
                      force_col_wise=True, deterministic=True, num_threads=5, verbosity=-1)

        def predict(training, held_out):
            i = training[start[training] & (weight[training] > 0)]
            ds = lgb.Dataset(X[i], label=label[i], weight=weight[i], init_score=offset[i])
            fit = lgb.train(params, ds, num_boost_round=rounds)
            return expit(offset[held_out] + fit.predict(X[held_out], raw_score=True))

        oof = np.empty(len(y))
        for fit, hold in folds:
            oof[hold] = predict(fit, hold)
        test_pred = predict(np.arange(len(y)), np.arange(len(y), len(X)))
        output[name] = oof, test_pred
        print(f"Fitted {name}", flush=True)
    return output
