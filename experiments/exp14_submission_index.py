"""Index-based submission (uses the leftover pandas index -> true simulator chunk).

Model: LightGBM boosted from the index theory model (th_pcond), on the v5 features + Markov-segment features,
mapped to P(churn | in test) with the per-chunk test-selection rates, 5 seeds. Label the top share of test users,
share = median over validation cutoffs of the share that maximised test-like balanced accuracy.
"""
import numpy as np
import polars as pl
import lightgbm as lgb
from evalkit import ROOT, report, weights
from modeling import feature_list
from cv import lgb_oof, logit, EVAL_FROM, to_test_prob
from exp13_index_combo import load_combo

tr, te = load_combo()
te = te.sort("uid")
feats = [f for f in feature_list(tr) if f != "_true_chunk"]
P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_child_samples=500, feature_fraction=0.7,
         bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=-1, seed=0)
oof, iters = lgb_oof(tr, feats, P, init_col="th_pcond")
oof_t = to_test_prob(oof, tr["chunk"].to_numpy())
report("OOF check (P churn | in test)", tr, oof_t)

T, y, w = tr["T"].to_numpy(), tr["y"].to_numpy(), weights(tr)
shares, baccs = [], []
for t in np.unique(T[T >= EVAL_FROM]):
    m = T == t
    o = np.argsort(-oof_t[m]); yy, ww = y[m][o], w[m][o]
    tpr = np.cumsum(ww * (yy == 1)) / (ww * (yy == 1)).sum()
    fpr = np.cumsum(ww * (yy == 0)) / (ww * (yy == 0)).sum()
    k = np.argmax(0.5 * (tpr + 1 - fpr)); shares.append(np.cumsum(ww)[k] / ww.sum())
share = float(np.median(shares))
# balanced accuracy actually obtained when using that fixed share at every cutoff
for t in np.unique(T[T >= EVAL_FROM]):
    m = T == t
    o = np.argsort(-oof_t[m]); yy, ww = y[m][o], w[m][o]
    flag = np.cumsum(ww) / ww.sum() <= share
    baccs.append(0.5 * ((ww * flag * (yy == 1)).sum() / (ww * (yy == 1)).sum()
                        + (ww * ~flag * (yy == 0)).sum() / (ww * (yy == 0)).sum()))
print(f"flag share {share:.3f} (range {min(shares):.3f}-{max(shares):.3f}); bal.acc with fixed share {np.mean(baccs):.4f}")

rounds = max(50, int(np.mean(iters) * 1.1))
X, Xt = tr.select(feats).to_numpy().astype(np.float32), te.select(feats).to_numpy().astype(np.float32)
init, init_t = logit(tr["th_pcond"].to_numpy()), logit(te["th_pcond"].to_numpy())
raw = np.zeros(len(te))
for sd in range(5):
    m = lgb.train({**P, "seed": sd}, lgb.Dataset(X, y, init_score=init), rounds)
    raw += m.predict(Xt, raw_score=True) / 5
p = to_test_prob(1 / (1 + np.exp(-(raw + init_t))), te["chunk"].to_numpy())
thr = np.quantile(p, 1 - share)
lab = pl.DataFrame({"id": te["uid"], "target": (p >= thr).astype(np.int64)})
sub = pl.read_csv(ROOT / "example_submission.csv").select("id").join(lab, on="id", how="left", maintain_order="left")
sub = sub.with_columns(pl.col("target").fill_null(0))
out = ROOT / "submissions" / "index_combo"
out.mkdir(parents=True, exist_ok=True)
sub.write_csv(out / "index_combo_balacc.csv")
pl.DataFrame({"id": te["uid"], "target": p}).write_csv(out / "index_combo_prob.csv")
print(f"rounds {rounds}; flagged {sub['target'].sum()} of {sub.height}; wrote {out}")
for f in ("theory_optimal/theory_1_balanced_accuracy_t0.230.csv", "noindex/noindex_segments_balacc.csv"):
    o = pl.read_csv(ROOT / "submissions" / f); j = sub.join(o, on="id", suffix="_o")
    print(f"agreement with {f}: {(j['target'] == j['target_o']).mean():.4f} (it flags {o['target'].sum()})")
