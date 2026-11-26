"""End-to-end: raw parquet -> features at the test cutoff -> theory model -> selection
adjustment -> submission CSV(s).

    python src/predict.py            # probability submission (theory model)
    python src/predict.py --blend    # also writes a theory + GBM-residual blend (probabilities)
    python src/threshold_submissions.py   # 0/1 label submissions (5 metric-targeted thresholds x 2 models)
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

from features import TEST_CUTOFF, add_transitions, features_at
from prep import ANON_USER, ROOT, build_tables
from selection import bootstrap_s0, fit_s0, shrink
from theory import session_table

OUT = ROOT / "submissions"


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def theory_predictions(verbose=True):
    ev, us = build_tables()
    ev = add_transitions(ev)
    S = session_table(ev)
    # every user alive at the cutoff (train + test); sorted so the seeded bootstrap is reproducible
    f = features_at(ev, us, TEST_CUTOFF + 1, S).sort("uid")
    p, pa = f["th_p"].to_numpy(), f["th_pa"].to_numpy()
    ch, is_test = f["chunk"].to_numpy(), f["is_test"].to_numpy()

    s0_mle, _ = fit_s0(p, pa, ch, is_test)
    s0_glob, _ = fit_s0(p, pa, ch, is_test, per_chunk=False)
    se = bootstrap_s0(p, pa, ch, is_test, n_boot=200).std(axis=0)
    s0, _ = shrink(s0_mle, se, s0_glob[0])
    r = p / np.maximum(pa, 1e-12)                      # P(churn | x, active in window)
    q = r / (r + s0[ch] * (1 - r))                      # P(churn | x, in test set)
    if verbose:
        print("s0 MLE", np.round(s0_mle, 4), "SE", np.round(se, 4), "-> shrunk", np.round(s0, 4))
        print("expected churners among alive users:", round(p.sum(), 1), "| sum q over test users:", round(q[is_test == 1].sum(), 1))
    return f.with_columns(pl.Series("r", r), pl.Series("q", q)), s0


def write_submission(df_scores: pl.DataFrame, col: str, name: str):
    sub = pl.read_csv(ROOT / "example_submission.csv").select("id")
    s = df_scores.select(pl.col("uid").alias("id"), pl.col(col).alias("target"))
    sub = sub.join(s, on="id", how="left", maintain_order="left")   # keep example_submission's id order
    # the catch-all logged-out/guest pseudo-user can never cancel
    zero = pl.lit(0, dtype=sub.schema["target"])
    sub = sub.with_columns(pl.when(pl.col("id") == int(ANON_USER)).then(zero).otherwise(pl.col("target")).alias("target"))
    assert sub["target"].null_count() == 0, "missing predictions"
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.write_csv(path)
    print(f"wrote {path} ({sub.height} rows, mean target {sub['target'].mean():.4f})")
    return sub


def gbm_residual_predictions(f_test: pl.DataFrame, rounds=80, seeds=(0, 1, 2, 3, 4)):
    """LightGBM boosted from the theory prediction (residual correction), trained on all cutoffs."""
    import lightgbm as lgb
    from dataset import get_data
    from modeling import prepare
    from cv import to_test_prob
    COMPACT = ["chunk", "paid_now", "th_pcond", "th_p", "th_pa", "th_pcond_28", "th_pcond_14", "th_pcond_nosw", "th_N", "th_E",
               "th_rate", "th_rate_post", "srate_3", "srate_7", "srate_14", "srate_28", "dsl", "ds_last_sess", "dsl_song",
               "gap_last_h", "gap_mean_h", "gap_med_h", "gap_std_h", "gap_max_h", "tenure", "reg_to_first", "ds_upg", "ds_dng",
               "ds_level_change", "paid_frac_all", "paid_sess_frac_all", "paid_sess_frac_28", "ns_paid_3", "ns_free_3",
               "ns_paid_7", "ns_free_7", "ns_paid_14", "ns_free_14", "ns_paid_28", "ns_free_28", "sess_last_len", "n_1", "n_3",
               "cut_dow"]
    tr, _ = get_data(tag="v5")
    tr = prepare(tr)
    te = prepare(f_test)
    X, y = tr.select(COMPACT).to_numpy().astype(np.float32), tr["y"].to_numpy()
    Xt = te.select(COMPACT).to_numpy().astype(np.float32)
    init, init_t = logit(tr["th_pcond"].to_numpy()), logit(te["th_pcond"].to_numpy())
    raw = np.zeros(len(te))
    for sd in seeds:
        P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_child_samples=500, feature_fraction=0.7,
                 bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=22, seed=sd,
                 deterministic=True, force_col_wise=True)
        m = lgb.train(P, lgb.Dataset(X, y, init_score=init), rounds)
        raw += m.predict(Xt, raw_score=True) / len(seeds)
    return 1 / (1 + np.exp(-(raw + init_t)))


if __name__ == "__main__":
    f, s0 = theory_predictions()
    test = f.filter(pl.col("is_test") == 1)
    write_submission(test, "q", "submission_theory.csv")
    if "--blend" in sys.argv:
        r_gbm = gbm_residual_predictions(test)
        ch = test["chunk"].to_numpy()
        q_gbm = r_gbm / (r_gbm + s0[ch] * (1 - r_gbm))
        q_blend = 1 / (1 + np.exp(-(0.7 * logit(test["q"].to_numpy()) + 0.3 * logit(q_gbm))))
        test = test.with_columns(pl.Series("q_blend", q_blend))
        write_submission(test, "q_blend", "submission_blend.csv")
        print("corr(theory, blend):", np.corrcoef(test["q"].to_numpy(), q_blend)[0, 1])
