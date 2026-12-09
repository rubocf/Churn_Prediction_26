"""CLEAN variants of both models: no information from the original pandas index and no inference about how the
test set was sampled.

    python src/clean_submissions.py

writes submissions/theory_clean/ and submissions/lgbm_clean/ (5 CSVs + README each). The existing pipeline and its
outputs are untouched.

What "clean" removes, compared with threshold_submissions.py:
  * `__index_level_0__` is never read: no chunks (all users form one population, chunk = 0) and events within the
    same second are ordered by (session, itemInSession) instead of the index.
  * nothing is learned from WHICH users are in the test file: no per-chunk selection rates s0, no restriction of the
    training population to users active after the cutoff (training uses every user still subscribed at the
    pseudo-cutoff), and no conversion of probabilities to the test composition.
  * thresholds are chosen only on validation data from the training period (pseudo-cutoffs 2018-10-22..11-10).
"""
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from cv import EVAL_FROM, lgb_oof
from dataset import default_cutoffs, encode_cats
from features import TEST_CUTOFF, add_transitions, build_dataset, features_at
from modeling import feature_list, prepare
from predict import OUT, write_submission
from prep import ANON_USER, DATA, PAGES
from theory import session_table
from thresholding import GRID, METRICS, apply_platt, platt, pseudo_test_curves

TARGETS = [
    ("balanced_accuracy", "balanced_accuracy", "balanced accuracy (= ROC-AUC computed on 0/1 labels)"),
    ("f1", "f1", "F1 of the churn class"),
    ("mcc", "mcc", "Matthews correlation coefficient"),
    ("macro_f1_kappa", "macro_f1", "macro-averaged F1, Cohen's kappa"),
    ("accuracy", "accuracy", "accuracy"),
]
LABELS = {"accuracy": "accuracy", "f1": "F1", "macro_f1": "macro-F1", "balanced_accuracy": "balanced acc.",
          "mcc": "MCC", "kappa": "kappa"}
P_BASE = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=200, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, n_jobs=-1, seed=0,
              deterministic=True, force_col_wise=True)
FOLDERS = {
    "theory": ("theory_clean", "Theory model, clean version",
               "Generative model of the simulator (Gamma-Poisson session rate, free/paid level chain, in-progress "
               "session) with ONE set of population parameters for all users; the score is P(churn in the next 10 "
               "days) for a still-subscribed user."),
    "lgbm": ("lgbm_clean", "LightGBM on all ~300 engineered features, clean version",
             "LightGBM (lr 0.02, 31 leaves, min 200 samples/leaf, 50% feature sampling, L2 10) trained on every "
             "user still subscribed at 34 daily pseudo-cutoffs; final model = average of 5 seeds."),
}
CLEAN_NOTE = ("Clean: no use of the original row index (no simulator-run/chunk information) and no inference about "
              "how the test set was sampled; thresholds are chosen on validation data only.")


def load_tables_clean():
    """Like prep.build_tables, but without reading __index_level_0__: chunk = 0 for everyone."""
    frames = [pl.read_parquet(DATA / name).with_columns(pl.lit(is_test, dtype=pl.Int8).alias("is_test"))
              for name, is_test in (("train.parquet", 0), ("test.parquet", 1))]
    raw = pl.concat(frames).with_columns(pl.lit(0, dtype=pl.Int8).alias("chunk"))
    raw = raw.filter(pl.col("userId") != ANON_USER)
    ev = raw.select(
        pl.col("userId").cast(pl.Int64).alias("uid"),
        (pl.col("ts") // 1000).alias("t"),
        pl.col("page").cast(pl.Enum(PAGES)),
        (pl.col("level") == "paid").cast(pl.Int8).alias("paid"),
        pl.col("sessionId").alias("sess"),
        pl.col("itemInSession").alias("item"),
        pl.col("length").fill_null(0.0).cast(pl.Float32),
        pl.col("status").cast(pl.Int16),
        pl.col("chunk"),
    ).sort(["uid", "t", "sess", "item"])
    us = raw.group_by("userId").agg(
        pl.col("is_test").first(), pl.col("chunk").first(), pl.col("gender").first(), pl.col("location").first(),
        pl.col("userAgent").first(), (pl.col("registration").first().cast(pl.Int64) // 1_000_000).alias("reg_t"),
    ).with_columns(pl.col("userId").cast(pl.Int64).alias("uid"))
    ua = pl.col("userAgent").fill_null("")
    us = us.with_columns(
        pl.col("location").str.extract(r", ([A-Z]{2})").alias("state"),
        pl.when(ua.str.contains("Windows")).then(pl.lit("win")).when(ua.str.contains("Macintosh")).then(pl.lit("mac"))
        .when(ua.str.contains("iPhone|iPad")).then(pl.lit("ios")).when(ua.str.contains("Linux")).then(pl.lit("linux"))
        .otherwise(pl.lit("other")).alias("os"),
        pl.when(ua.str.contains("Firefox")).then(pl.lit("firefox")).when(ua.str.contains("Chrome")).then(pl.lit("chrome"))
        .when(ua.str.contains("Trident|MSIE")).then(pl.lit("ie")).when(ua.str.contains("Safari")).then(pl.lit("safari"))
        .otherwise(pl.lit("other")).alias("browser"),
        (pl.col("gender") == "M").cast(pl.Int8).alias("male"),
    ).drop("userId").sort("uid")
    return ev, us


def build_data():
    """All subscribed users at 34 daily pseudo-cutoffs (labels: cancellation in the next 10 days) + test features."""
    ev, us = load_tables_clean()
    ev = add_transitions(ev)
    S = session_table(ev)
    tr = build_dataset(ev, us, default_cutoffs(), active_only=False, S=S)
    te = features_at(ev, us, TEST_CUTOFF + 1, S).filter(pl.col("is_test") == 1)
    both = encode_cats(pl.concat([tr.with_columns(pl.lit(0).alias("_te")), te.with_columns(pl.lit(1).alias("_te"))],
                                 how="diagonal_relaxed"))
    tr = both.filter(pl.col("_te") == 0).drop("_te")
    te = both.filter(pl.col("_te") == 1).drop(["_te", "y", "n_future", "active_fut"], strict=False)
    return prepare(tr), prepare(te).sort("uid")


def lgbm_scores(trd, ted):
    feats = feature_list(trd)
    y = trd["y"].to_numpy()
    r_oof, iters = lgb_oof(trd, feats, P_BASE)
    rounds = int(np.mean(iters) * 1.1)
    X = trd.select(feats).to_numpy().astype(np.float32)
    Xt = ted.select(feats).to_numpy().astype(np.float32)
    raw = np.zeros(len(ted))
    for sd in range(5):
        m = lgb.train({**P_BASE, "seed": sd}, lgb.Dataset(X, y, feature_name=feats), rounds)
        raw += m.predict(Xt, raw_score=True) / 5
    print(f"LightGBM (clean): {len(feats)} features, OOF best iterations {iters}, final {rounds} rounds x 5 seeds")
    return r_oof, 1 / (1 + np.exp(-raw))


def build(model, r_oof, r_te, T, y, uid_te):
    ev_rows = T >= EVAL_FROM
    ab = platt(r_oof[ev_rows], y[ev_rows])
    q_oof, q_te = apply_platt(r_oof, ab), apply_platt(r_te, ab)
    P = pseudo_test_curves(T, y, q_oof, np.ones(len(y)))          # validation: real outcomes, natural population
    aucs = [roc_auc_score(y[T == t], q_oof[T == t]) for t in np.unique(T[ev_rows])]
    folder, title, desc = FOLDERS[model]
    print(f"   {model}: validation AUC {np.mean(aucs):.4f}")
    rows = []
    scores_df = pl.DataFrame({"uid": uid_te, "q": q_te})
    for i, (tag, metric, best_for) in enumerate(TARGETS, start=1):
        k = int(np.argmax(P[metric]))
        thr = float(GRID[k])
        name = f"{folder}/{model}_clean_{i}_{tag}_t{thr:.3f}.csv"
        lab = scores_df.with_columns((pl.col("q") >= thr).cast(pl.Int64).alias("label"))
        sub = write_submission(lab, "label", name)
        rows.append(dict(file=name.split("/")[1], best_for=best_for, threshold=thr, ones=int(sub["target"].sum()),
                         val={m: P[m][k] for m in METRICS}, metric=metric))
    write_readme(folder, title, desc, rows, float(np.mean(aucs)), ab)
    return dict(rows=rows, q_te=q_te, P=P, ab=ab, auc=float(np.mean(aucs)), folder=folder)


def write_readme(folder, title, desc, rows, auc, ab):
    lines = [f"# {title}: 0/1 submissions", "", desc, "", CLEAN_NOTE, "",
             f"Validation (20 pseudo-cutoffs 2018-10-22..11-10, all subscribed users, out-of-fold for LightGBM): "
             f"mean AUC {auc:.4f}.", "",
             "Each threshold applies to the model's calibrated P(churn in the next 10 days) and maximises one metric "
             "on the validation data. Balanced accuracy (and AUC) do not depend on the share of churners, so that "
             "threshold transfers to the test set; the other metrics do depend on it, and the test set has far more "
             "churners than the validation population, so their files are much less reliable.", "",
             "| File | Best for | Threshold | Users labelled 1 | Validation score |", "|---|---|---|---|---|"]
    for r in rows:
        m = r["metric"]
        lines.append(f"| `{r['file']}` | {r['best_for']} | {r['threshold']:.3f} | {r['ones']} | "
                     f"{LABELS[m]} {r['val'][m]:.3f} |")
    lines += ["", f"Platt calibration on validation rows: a = {ab[0]:.3f}, b = {ab[1]:.3f}.", "",
              f"Created by `{folder}_submissions.ipynb`; `python src/clean_submissions.py` writes identical files."]
    (OUT / folder / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / folder / 'README.md'}")


def main():
    t0 = time.time()
    trd, ted = build_data()
    print(f"training rows {trd.height:,} ({trd['y'].mean():.2%} churn), test users {ted.height:,} ({time.time() - t0:.0f}s)")
    T, y, uid_te = trd["T"].to_numpy(), trd["y"].to_numpy(), ted["uid"].to_numpy()
    out = {"theory": build("theory", trd["th_p"].to_numpy(), ted["th_p"].to_numpy(), T, y, uid_te)}
    r_oof, r_te = lgbm_scores(trd, ted)
    out["lgbm"] = build("lgbm", r_oof, r_te, T, y, uid_te)
    return out


if __name__ == "__main__":
    main()
