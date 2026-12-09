"""Stacking: a small LightGBM meta-model on the base models' out-of-fold predictions + a few raw context features.

Base members (logit of P(churn | active)): idx, seg, cau, th, ths, tabm, gru.
Context: chunk, paid_now, ds_last_sess, nsess_7, nsess_28, gap_last_h, seg_p* (segment posteriors).
Meta-model trained on ALL training cutoffs with user-grouped folds; scored on cutoffs >= EVAL_FROM with the same
fixed-share test-like balanced accuracy as exp18/19. Prediction mapped to P(churn | in test) with per-chunk rates.
Output: submissions/multi_blend/stack.csv and stack_blend.csv (rank-average of stack with blend_all members).
"""
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.stats import rankdata

from evalkit import ROOT, weights
from modeling import prepare
from cv import to_test_prob, logit, fold_ids, EVAL_FROM, S0
from exp13_index_combo import load_combo

KEY = ["uid", "T"]
CTX = ["paid_now", "ds_last_sess", "nsess_7", "nsess_28", "gap_last_h"]
tri, tei = load_combo()
SEGP = [c for c in tri.columns if c.startswith("seg_p")]

base = tri.select(*KEY, "y", "_true_chunk", "chunk", *CTX, *SEGP).with_columns(
    pl.Series("idx", np.load(ROOT / "work" / "oof_combo_boost.npy")),
    pl.Series("th", tri["th_pcond"].to_numpy()), pl.Series("ths", tri["ths_pcond"].to_numpy()))
trs = prepare(pl.read_parquet(ROOT / "work_none" / "train_seg.parquet")).select(*KEY)
trc_ = prepare(pl.read_parquet(ROOT / "work_none" / "train_seg_causal.parquet")).select(*KEY)
trc = prepare(pl.read_parquet(ROOT / "work_none" / "train_clean.parquet")).select(*KEY)
df = (base.join(trs.with_columns(pl.Series("seg", np.load(ROOT / "work_none/oof18_seg.npy"))), on=KEY)
      .join(trc_.with_columns(pl.Series("cau", np.load(ROOT / "work_none/oof18_cau.npy"))), on=KEY)
      .join(trc.with_columns(pl.Series("tabm", np.load(ROOT / "work_none/clean_oof_tabm.npy")),
                             pl.Series("gru", np.load(ROOT / "work_none/clean_oof_gru_hybrid.npy"))), on=KEY)
      .sort("T", "uid"))
MEM = ["idx", "seg", "cau", "th", "ths", "tabm", "gru"]
print("rows", df.height)


def design(d):
    cols = [logit(d[m].to_numpy()) for m in MEM] + [d[c].to_numpy().astype(float) for c in ["chunk", *CTX, *SEGP]]
    return np.column_stack(cols).astype(np.float32)


X, y, T, uid = design(df), df["y"].to_numpy(), df["T"].to_numpy(), df["uid"].to_numpy()
init = logit(df["idx"].to_numpy())
w = weights(df)
ev = T >= EVAL_FROM
cut = [np.where((T == t))[0] for t in np.unique(T[ev])]


def score(s):
    shares, curves = [], []
    for ix in cut:
        o = np.argsort(-s[ix]); yy, ww = y[ix][o], w[ix][o]
        tpr = np.cumsum(ww * (yy == 1)) / (ww * (yy == 1)).sum()
        fpr = np.cumsum(ww * (yy == 0)) / (ww * (yy == 0)).sum()
        cs = np.cumsum(ww) / ww.sum(); ba = 0.5 * (tpr + 1 - fpr)
        shares.append(cs[np.argmax(ba)]); curves.append((cs, ba))
    sh = float(np.median(shares))
    return float(np.mean([ba[min(np.searchsorted(cs, sh), len(ba) - 1)] for cs, ba in curves])), sh


def per_cut_rank(v):
    r = np.zeros(len(v))
    for t in np.unique(T):
        m = T == t; r[m] = rankdata(v[m]) / m.sum()
    return r


chunk = df["chunk"].to_numpy()
q_idx = to_test_prob(df["idx"].to_numpy(), chunk)
ref = 2 * per_cut_rank(q_idx) + 0.5 * per_cut_rank(df["seg"].to_numpy())
print(f"idx alone {score(q_idx)[0]:.4f} | blend_all {score(ref)[0]:.4f}")

PARAMS = {
    "small": dict(objective="binary", learning_rate=0.02, num_leaves=7, min_child_samples=2000, feature_fraction=0.8,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=-1),
    "tiny": dict(objective="binary", learning_rate=0.02, num_leaves=4, min_child_samples=5000, feature_fraction=0.8,
                 bagging_fraction=0.7, bagging_freq=1, lambda_l2=100.0, verbose=-1, n_jobs=-1),
}
fold = fold_ids(uid, 5, 7)
results = {}
for name, P in PARAMS.items():
    oof, iters = np.zeros(len(y)), []
    for k in range(5):
        tr, va = fold != k, fold == k
        es = va & ev
        d_tr = lgb.Dataset(X[tr], y[tr], init_score=init[tr])
        d_va = lgb.Dataset(X[es], y[es], init_score=init[es])
        m = lgb.train({**P, "seed": k}, d_tr, 2000, valid_sets=[d_va],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        iters.append(m.best_iteration)
        oof[va] = m.predict(X[va], raw_score=True, num_iteration=m.best_iteration) + init[va]
    p = 1 / (1 + np.exp(-oof))
    q = to_test_prob(p, chunk)
    s_st = score(q)[0]
    s_mix = score(per_cut_rank(q) + 0.5 * ref / 2.5)[0]
    print(f"stack[{name}] iters {iters}: alone {s_st:.4f} | stack+blend {s_mix:.4f}")
    results[name] = (s_st, s_mix, int(np.mean(iters) * 1.1), P, q)

# ---- choose and build test ----
name = max(results, key=lambda n: results[n][0])
s_st, s_mix, rounds, P, q = results[name]
use_mix = s_mix > s_st
print(f"chosen: {name}, {'stack+blend' if use_mix else 'stack alone'}")

tec = prepare(pl.read_parquet(ROOT / "work_none" / "test_clean.parquet")).sort("uid").select("uid")
tcl = tec.with_columns(pl.Series("tabm", np.load(ROOT / "work_none/clean_test_tabm.npy")),
                       pl.Series("gru", np.load(ROOT / "work_none/clean_test_gru_hybrid.npy")))
pr = lambda f, n: pl.read_csv(ROOT / "submissions" / f).rename({"id": "uid", "target": n})
te = (tei.select("uid", "chunk", *CTX, *SEGP, pl.col("th_pcond").alias("th"), pl.col("ths_pcond").alias("ths"))
      .join(pr("index_combo/index_combo_prob.csv", "q_idx"), on="uid")
      .join(pr("noindex/noindex_segments_prob.csv", "seg"), on="uid")
      .join(pr("noindex_causal/noindex_causal_prob.csv", "cau"), on="uid")
      .join(tcl, on="uid"))
s0c = S0[te["chunk"].to_numpy()]
qi = te["q_idx"].to_numpy()
te = te.with_columns(pl.Series("idx", qi * s0c / (1 - qi + qi * s0c)))   # back to P(churn | active)
Xt, init_t = design(te), logit(te["idx"].to_numpy())
raw = np.zeros(te.height)
for sd in range(5):
    m = lgb.train({**P, "seed": sd}, lgb.Dataset(X, y, init_score=init), rounds)
    raw += m.predict(Xt, raw_score=True) / 5
qt = to_test_prob(1 / (1 + np.exp(-(raw + init_t))), te["chunk"].to_numpy())
rk = lambda v: rankdata(v) / len(v)
ref_t = 2 * rk(qi) + 0.5 * rk(te["seg"].to_numpy())
st = rk(qt) + 0.5 * ref_t / 2.5 if use_mix else qt
s_val = per_cut_rank(q) + 0.5 * ref / 2.5 if use_mix else q
share = score(s_val)[1]
lab = pl.DataFrame({"id": te["uid"], "target": (st >= np.quantile(st, 1 - share)).astype(np.int64)})
sub = pl.read_csv(ROOT / "example_submission.csv").select("id").join(lab, on="id", how="left", maintain_order="left")
sub = sub.with_columns(pl.col("target").fill_null(0))
assert sub.height == 2904 and sub["id"].n_unique() == 2904 and set(sub["target"].unique()) <= {0, 1}
sub.write_csv(ROOT / "submissions/multi_blend/stack.csv")
old = pl.read_csv(ROOT / "submissions/multi_blend/blend_all.csv").join(sub, on="id", suffix="_n")
print(f"test rows {te.height}; share {share:.3f}; flagged {sub['target'].sum()}; "
      f"changed vs blend_all: {(old['target'] != old['target_n']).sum()}")
