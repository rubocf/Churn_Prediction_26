"""Exploit-free model: no index, no Markov chains, no test-selection knowledge, no constants fitted on future data.

* Rows: every user who has not cancelled at the cutoff (no "active in the future" filter).
* Features: plain behaviour features computed from events before the cutoff.
* Validation: out-of-fold by user, plain (unweighted) balanced accuracy on cutoffs >= 2018-10-22.
* Threshold: a probability threshold chosen on validation, applied as-is to the test users.
The true chunk / test-like weighting is used ONLY in the last printed line, to compare with earlier numbers.
"""
import re
import numpy as np
import polars as pl
import lightgbm as lgb
from evalkit import ROOT, report
from modeling import prepare, feature_list
from cv import lgb_oof, EVAL_FROM

tr = prepare(pl.read_parquet(ROOT / "work_none" / "train_clean.parquet"))
te = prepare(pl.read_parquet(ROOT / "work_none" / "test_clean.parquet")).sort("uid")
true = pl.read_parquet(ROOT / "work" / "users.parquet").select("uid", pl.col("chunk").alias("_true_chunk"))
tr = tr.join(true, on="uid", how="left", maintain_order="left")

MARKOV_THEORY = r"^(th_|p_chain|p_act_chain)"
SIM_MODEL = r"^(p_bayes|p_active_bayes|srate_bayes|eh_|ehnow_|p_ehnow_|h_|haz|r_haz|trend_haz|pchurn_)"
base = [f for f in feature_list(tr) if f not in ("chunk", "_true_chunk")]
SETS = {
    "generic": [f for f in base if not re.match(MARKOV_THEORY, f) and not re.match(SIM_MODEL, f)],
    "generic + learned page risk": [f for f in base if not re.match(MARKOV_THEORY, f)],
}
P = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=200, feature_fraction=0.5,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, n_jobs=-1, seed=0)


def clean_bacc(df, p):
    """Plain balanced accuracy per cutoff: best value, and value at one shared probability threshold."""
    T, y = df["T"].to_numpy(), df["y"].to_numpy()
    best, thr = [], []
    for t in np.unique(T[T >= EVAL_FROM]):
        m = T == t
        o = np.argsort(-p[m]); yy = y[m][o]
        ba = 0.5 * (np.cumsum(yy) / yy.sum() + 1 - np.cumsum(1 - yy) / (1 - yy).sum())
        k = np.argmax(ba); best.append(ba[k]); thr.append(p[m][o][k])
    th = float(np.median(thr))
    at = []
    for t in np.unique(T[T >= EVAL_FROM]):
        m = T == t; f = p[m] >= th; yy = y[m]
        at.append(0.5 * (f[yy == 1].mean() + 1 - f[yy == 0].mean()))
    return np.mean(best), np.mean(at), th


def main():
  for name, feats in SETS.items():
    oof, iters = lgb_oof(tr, feats, P)
    b, a, th = clean_bacc(tr, oof)
    act = (tr["active_fut"] == 1).to_numpy()
    print(f"\n[{name}] {len(feats)} features, iters {iters}")
    print(f"  clean validation: best bal.acc {b:.4f} | at fixed threshold {th:.4f}: {a:.4f}")
    # test prediction with the clean threshold
    X, Xt = tr.select(feats).to_numpy().astype(np.float32), te.select(feats).to_numpy().astype(np.float32)
    y = tr["y"].to_numpy(); rounds = max(50, int(np.mean(iters) * 1.1)); pt = np.zeros(len(te))
    for sd in range(3):
        pt += lgb.train({**P, "seed": sd}, lgb.Dataset(X, y), rounds).predict(Xt) / 3
    lab = pl.DataFrame({"id": te["uid"], "target": (pt >= th).astype(np.int64)})
    sub = pl.read_csv(ROOT / "example_submission.csv").select("id").join(lab, on="id", how="left", maintain_order="left")
    sub = sub.with_columns(pl.col("target").fill_null(0))
    slug = name.replace(" + ", "_").replace(" ", "_")
    sub.write_csv(ROOT / "submissions" / "noindex" / f"clean_{slug}.csv")
    print(f"  test: flagged {sub['target'].sum()} of {sub.height} ({sub['target'].mean():.1%})")
    # comparison only (uses true chunk + test-selection knowledge for SCORING, not for the model)
    report("  [comparison only] test-like score", tr.filter(pl.Series(act)), oof[act])


if __name__ == "__main__":
    main()
