"""Index-free blend: segment model (exp08) + causal-segment model (exp16).

Both models are re-run out-of-fold on their training sets, aligned on (uid, T), and blended by averaging per-cutoff
ranks. The blend weight and the flagged share are chosen on validation only (cutoffs >= EVAL_FROM). The test blend
averages the ranks of the two saved test probability files.

Output: submissions/blend/blend_noindex_balacc.csv (+ _score.csv)
"""
import numpy as np
import polars as pl
from scipy.stats import rankdata

from evalkit import ROOT, report, weights
from modeling import prepare, feature_list
from cv import lgb_oof, EVAL_FROM

true = pl.read_parquet(ROOT / "work" / "users.parquet").select("uid", pl.col("chunk").alias("_true_chunk"))
P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_child_samples=500, feature_fraction=0.7,
         bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=-1, seed=0)


def oof_for(path):
    tr = prepare(pl.read_parquet(path)).join(true, on="uid", how="left", maintain_order="left")
    feats = [f for f in feature_list(tr) if f != "_true_chunk"]
    oof, _ = lgb_oof(tr, feats, P, init_col="ths_pcond")
    return tr.select("uid", "T", "y", "_true_chunk").with_columns(pl.Series("p", oof))


a = oof_for(ROOT / "work_none" / "train_seg.parquet")
b = oof_for(ROOT / "work_none" / "train_seg_causal.parquet")
df = a.join(b.select("uid", "T", pl.col("p").alias("p_b")), on=["uid", "T"], how="inner").sort("T", "uid")
print(f"aligned rows: {df.height} (a {a.height}, b {b.height})")

# per-cutoff ranks in [0, 1]
T = df["T"].to_numpy()
ra, rb = np.zeros(df.height), np.zeros(df.height)
for t in np.unique(T):
    m = T == t
    ra[m] = rankdata(df["p"].to_numpy()[m]) / m.sum()
    rb[m] = rankdata(df["p_b"].to_numpy()[m]) / m.sum()

y, w = df["y"].to_numpy(), weights(df)
res = {}
for wa in np.round(np.arange(0, 1.01, 0.1), 1):
    res[wa] = report(f"blend weight on segments = {wa}", df, wa * ra + (1 - wa) * rb)["bacc"]
best_w = max(res, key=res.get)
print(f"best weight {best_w}: bal.acc {res[best_w]:.4f} vs segments alone {res[1.0]:.4f} (+{res[best_w] - res[1.0]:.4f})")

s = best_w * ra + (1 - best_w) * rb
shares = []
for t in np.unique(T[T >= EVAL_FROM]):
    m = T == t
    o = np.argsort(-s[m]); yy, ww = y[m][o], w[m][o]
    tpr = np.cumsum(ww * (yy == 1)) / (ww * (yy == 1)).sum()
    fpr = np.cumsum(ww * (yy == 0)) / (ww * (yy == 0)).sum()
    shares.append(np.cumsum(ww)[np.argmax(0.5 * (tpr + 1 - fpr))] / ww.sum())
share = float(np.median(shares))
print(f"best flagged share: median {share:.3f}")

ta = pl.read_csv(ROOT / "submissions/noindex/noindex_segments_prob.csv")
tb = pl.read_csv(ROOT / "submissions/noindex_causal/noindex_causal_prob.csv").rename({"target": "t_b"})
te = ta.join(tb, on="id")
st = best_w * rankdata(te["target"].to_numpy()) / te.height + (1 - best_w) * rankdata(te["t_b"].to_numpy()) / te.height
lab = pl.DataFrame({"id": te["id"], "target": (st >= np.quantile(st, 1 - share)).astype(np.int64)})
sub = pl.read_csv(ROOT / "example_submission.csv").select("id").join(lab, on="id", how="left", maintain_order="left")
sub = sub.with_columns(pl.col("target").fill_null(0))
ex = pl.read_csv(ROOT / "example_submission.csv")
assert sub.height == ex.height and set(sub["id"]) == set(ex["id"]) and set(sub["target"].unique()) <= {0, 1}
out = ROOT / "submissions" / "blend"
out.mkdir(parents=True, exist_ok=True)
sub.write_csv(out / "blend_noindex_balacc.csv")
pl.DataFrame({"id": te["id"], "target": st}).write_csv(out / "blend_noindex_score.csv")
old = pl.read_csv(ROOT / "submissions/noindex/noindex_segments_balacc.csv")
j = sub.join(old, on="id", suffix="_o")
print(f"flagged {sub['target'].sum()} of {sub.height}; labels changed vs 0.72156 file: {(j['target'] != j['target_o']).sum()}")
