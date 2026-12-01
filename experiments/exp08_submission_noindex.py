"""Index-free submission: LightGBM boosted from the soft-segment theory model, 0/1 labels for balanced accuracy.

Threshold: flag the top share of test users, where the share is the one that maximised balanced accuracy on the
test-like pseudo test sets (out-of-fold, cutoffs >= 2018-10-22).
"""
import numpy as np
import polars as pl
import lightgbm as lgb
from evalkit import ROOT, report, weights
from modeling import prepare, feature_list
from cv import lgb_oof, logit, EVAL_FROM

true = pl.read_parquet(ROOT / "work" / "users.parquet").select("uid", pl.col("chunk").alias("_true_chunk"))
tr = prepare(pl.read_parquet(ROOT / "work_none" / "train_seg.parquet")).join(true, on="uid", how="left", maintain_order="left")
te = prepare(pl.read_parquet(ROOT / "work_none" / "test_seg.parquet")).sort("uid")
feats = [f for f in feature_list(tr) if f != "_true_chunk"]
P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_child_samples=500, feature_fraction=0.7,
         bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=-1, seed=0)
oof, iters = lgb_oof(tr, feats, P, init_col="ths_pcond")
report("OOF check", tr, oof)

# best flagged share (weighted, i.e. share of a test-like set) per validation cutoff
T, y, w = tr["T"].to_numpy(), tr["y"].to_numpy(), weights(tr)
shares = []
for t in np.unique(T[T >= EVAL_FROM]):
    m = T == t
    o = np.argsort(-oof[m]); yy, ww = y[m][o], w[m][o]
    tpr = np.cumsum(ww * (yy == 1)) / (ww * (yy == 1)).sum()
    fpr = np.cumsum(ww * (yy == 0)) / (ww * (yy == 0)).sum()
    k = np.argmax(0.5 * (tpr + 1 - fpr))
    shares.append(np.cumsum(ww)[k] / ww.sum())
share = float(np.median(shares))
print(f"best flagged share per cutoff: median {share:.3f} (range {min(shares):.3f}-{max(shares):.3f})")

rounds = max(50, int(np.mean(iters) * 1.1))
X, Xt = tr.select(feats).to_numpy().astype(np.float32), te.select(feats).to_numpy().astype(np.float32)
init, init_t = logit(tr["ths_pcond"].to_numpy()), logit(te["ths_pcond"].to_numpy())
raw = np.zeros(len(te))
for sd in range(5):
    m = lgb.train({**P, "seed": sd}, lgb.Dataset(X, y, init_score=init), rounds)
    raw += m.predict(Xt, raw_score=True) / 5
p = 1 / (1 + np.exp(-(raw + init_t)))
thr = np.quantile(p, 1 - share)
lab = pl.DataFrame({"id": te["uid"], "target": (p >= thr).astype(np.int64)})
sub = pl.read_csv(ROOT / "example_submission.csv").select("id").join(lab, on="id", how="left", maintain_order="left")
sub = sub.with_columns(pl.col("target").fill_null(0))   # the anonymous catch-all user is not in te -> 0
out = ROOT / "submissions" / "noindex"
out.mkdir(parents=True, exist_ok=True)
sub.write_csv(out / "noindex_segments_balacc.csv")
pl.DataFrame({"id": te["uid"], "target": p}).write_csv(out / "noindex_segments_prob.csv")
print(f"rounds {rounds}; flagged {sub['target'].sum()} of {sub.height}; wrote {out}")

# agreement with Ruben's balanced-accuracy file
rub = pl.read_csv(ROOT / "submissions/theory_optimal/theory_1_balanced_accuracy_t0.230.csv")
j = sub.join(rub, on="id", suffix="_rub")
print("agreement with theory_1_balanced_accuracy:", round((j["target"] == j["target_rub"]).mean(), 4), "| Ruben flags", rub["target"].sum())
