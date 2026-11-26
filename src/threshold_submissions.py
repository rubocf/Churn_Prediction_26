"""Five metric-targeted 0/1 submissions for each of two models.

    python src/threshold_submissions.py

writes
  submissions/theory_optimal/   - generative theory model + test-selection transform (validation AUC 0.763)
  submissions/lgbm/            - LightGBM on all ~300 engineered features   (validation AUC ~0.76)
each with 5 CSVs (one per target metric) and a README.md describing them.

How thresholds are chosen (see thresholding.py): each model's P(churn | x, active) is Platt-calibrated on out-of-fold
rows, mapped to q = P(churn | x, in test) with the per-chunk selection rates, and for every target metric the
threshold maximises the expected metric over the test users (labels ~ Bernoulli(q)). The choice is cross-checked on
20 test-like pseudo test sets built from earlier cutoffs.
"""
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from cv import EVAL_FROM, lgb_oof
from dataset import get_data
from modeling import feature_list, prepare
from predict import OUT, theory_predictions, write_submission
from thresholding import GRID, METRICS, apply_platt, expected_curves, platt, pseudo_test_curves, to_test_prob

# (file tag, metric that picks the threshold, metrics the file is (near-)optimal for)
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
    "theory": ("theory_optimal", "Theory model (best model)",
               "Generative model of the simulator (Gamma-Poisson session rate, free/paid level chain, in-progress "
               "session) followed by the test-selection transform."),
    "lgbm": ("lgbm", "LightGBM on all ~300 engineered features",
             "LightGBM (lr 0.02, 31 leaves, min 200 samples/leaf, 50% feature sampling, L2 10) trained on 489k "
             "user-cutoff rows; final model = average of 5 seeds; probabilities mapped to the test composition with "
             "the same selection transform."),
}


def model_scores():
    """Out-of-fold and test P(churn | x, active) for both models, plus shared data."""
    t0 = time.time()
    f_all, s0 = theory_predictions(verbose=False)
    test_th = f_all.filter(pl.col("is_test") == 1).sort("uid")
    trd, ted = get_data(tag="v5")
    trd, ted = prepare(trd), prepare(ted).sort("uid")
    assert (ted["uid"].to_numpy() == test_th["uid"].to_numpy()).all()
    y = trd["y"].to_numpy()

    feats = feature_list(trd)
    r_oof_lgb, iters = lgb_oof(trd, feats, P_BASE)
    rounds = int(np.mean(iters) * 1.1)
    X = trd.select(feats).to_numpy().astype(np.float32)
    Xt = ted.select(feats).to_numpy().astype(np.float32)
    raw = np.zeros(len(ted))
    for sd in range(5):
        m = lgb.train({**P_BASE, "seed": sd}, lgb.Dataset(X, y, feature_name=feats), rounds)
        raw += m.predict(Xt, raw_score=True) / 5
    print(f"LightGBM: {len(feats)} features, OOF best iterations {iters}, final {rounds} rounds x 5 seeds "
          f"({time.time() - t0:.0f}s)")
    scores = {"theory": (trd["th_pcond"].to_numpy(), test_th["r"].to_numpy()),
              "lgbm": (r_oof_lgb, 1 / (1 + np.exp(-raw)))}
    meta = dict(T=trd["T"].to_numpy(), y=y, chunk=trd["chunk"].to_numpy(), chunk_te=ted["chunk"].to_numpy(),
                uid_te=ted["uid"].to_numpy(), s0=s0)
    return scores, meta


def build(model, r_oof, r_te, meta):
    T, y, ch, s0 = meta["T"], meta["y"], meta["chunk"], meta["s0"]
    ev_rows = T >= EVAL_FROM
    ab = platt(r_oof[ev_rows], y[ev_rows])
    q_oof = to_test_prob(apply_platt(r_oof, ab), ch, s0)
    q_te = to_test_prob(apply_platt(r_te, ab), meta["chunk_te"], s0)
    E, pos = expected_curves(q_te)
    P = pseudo_test_curves(T, y, q_oof, np.where(y == 1, 1.0, s0[ch]))
    folder, title, desc = FOLDERS[model]
    auc, wauc = validation_auc(T, y, q_oof, ch, s0)
    desc += (f" Validation over the 20 pseudo-cutoffs from 2018-10-22 (out-of-fold for LightGBM): AUC {auc:.4f} on "
             f"window-active users, {wauc:.4f} on test-like weighted pseudo test sets.")
    print(f"   validation AUC {auc:.4f} | test-like wAUC {wauc:.4f}")
    rows = []
    scores_df = pl.DataFrame({"uid": meta["uid_te"], "q": q_te})
    for i, (tag, metric, best_for) in enumerate(TARGETS, start=1):
        k = int(np.argmax(E[metric]))
        thr = float(GRID[k])
        name = f"{folder}/{model}_{i}_{tag}_t{thr:.3f}.csv"
        lab = scores_df.with_columns((pl.col("q") >= thr).cast(pl.Int64).alias("label"))
        sub = write_submission(lab, "label", name)
        rows.append(dict(file=name.split("/")[1], best_for=best_for, threshold=thr, ones=int(sub["target"].sum()),
                         exp={m: E[m][k] for m in METRICS}, pseudo={m: P[m][k] for m in METRICS},
                         pseudo_best={m: P[m].max() for m in METRICS}, metric=metric))
    write_readme(folder, title, desc, rows, q_te, ab)
    return dict(rows=rows, q_te=q_te, E=E, P=P, ab=ab, auc=auc, wauc=wauc, folder=folder)


def validation_auc(T, y, q, chunk, s0):
    """Mean per-cutoff AUC, plain and with non-churners weighted by s0[chunk] (test composition)."""
    a, aw = [], []
    for t in np.unique(T[T >= EVAL_FROM]):
        m = T == t
        a.append(roc_auc_score(y[m], q[m]))
        aw.append(roc_auc_score(y[m], q[m], sample_weight=np.where(y[m] == 1, 1.0, s0[chunk[m]])))
    return float(np.mean(a)), float(np.mean(aw))


def write_readme(folder, title, desc, rows, q_te, ab):
    allzero_acc = 1 - q_te.mean()
    lines = [f"# {title}: 0/1 submissions", "", desc, "",
             "Each file labels a user 1 when the model's calibrated probability of churning *given that the user is in "
             "the test set* is at least the threshold. Each threshold maximises the expected value of one metric over "
             "the test users. The \"simulated\" column is the same metric measured on 20 test-like pseudo test sets "
             "from earlier dates (real outcomes), which validates the choice.", "",
             "| File | Best for | Threshold | Users labelled 1 | Expected on test | Simulated test sets |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        m = r["metric"]
        lines.append(f"| `{r['file']}` | {r['best_for']} | {r['threshold']:.3f} | {r['ones']} | "
                     f"{LABELS[m]} {r['exp'][m]:.3f} | {LABELS[m]} {r['pseudo'][m]:.3f} (best possible {r['pseudo_best'][m]:.3f}) |")
    lines += ["", "Expected score of every file under every metric (on the test users):", "",
              "| File | " + " | ".join(LABELS[m] for m in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for r in rows:
        lines.append(f"| `{r['file']}` | " + " | ".join(f"{r['exp'][m]:.3f}" for m in METRICS) + " |")
    lines += ["", f"For reference, predicting 0 for everyone scores accuracy ≈ {allzero_acc:.3f} (F1 = 0). "
              f"Expected churners among the test users: {q_te.sum():.0f} of {len(q_te)}.",
              f"Platt calibration of the model on out-of-fold rows: a = {ab[0]:.3f}, b = {ab[1]:.3f}.", "",
              f"Created by `{folder}_submissions.ipynb`; `python src/threshold_submissions.py` writes identical files."]
    path = OUT / folder / "README.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def main():
    scores, meta = model_scores()
    out = {}
    for model, (r_oof, r_te) in scores.items():
        print(f"== {model}")
        out[model] = build(model, r_oof, r_te, meta)
    return out


if __name__ == "__main__":
    main()
