"""Multi-model rank blend, validated out-of-fold on the test-like pseudo test sets.

Models (validation OOF + test predictions):
  idx   index LightGBM (exp14), mapped to P(churn | in test) with per-chunk selection rates   [uses index]
  seg   index-free segment LightGBM (exp08)
  cau   index-free causal-segment LightGBM (exp16)
  tabm, realmlp, gru   exploit-free clean models (exp11/exp12)
Blend = weighted mean of per-cutoff ranks. Score = balanced accuracy with ONE fixed flagged share for all cutoffs
(the share is chosen as the median best share, as in the real submission). Weights by coordinate search.
"""
import itertools
import numpy as np
import polars as pl
from scipy.stats import rankdata

from evalkit import ROOT, weights
from modeling import prepare, feature_list
from cv import lgb_oof, to_test_prob, EVAL_FROM
from exp13_index_combo import load_combo

true = pl.read_parquet(ROOT / "work" / "users.parquet").select("uid", pl.col("chunk").alias("_true_chunk"))
P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_child_samples=500, feature_fraction=0.7,
         bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=-1, seed=0)
KEY = ["uid", "T"]

# ---- OOF predictions -------------------------------------------------------------------------------------------
tri, _ = load_combo()
idx = tri.select(*KEY, "y", "_true_chunk").with_columns(
    pl.Series("idx", to_test_prob(np.load(ROOT / "work" / "oof_combo_boost.npy"), tri["chunk"].to_numpy())))


def seg_oof(path, name):
    tr = prepare(pl.read_parquet(path)).join(true, on="uid", how="left", maintain_order="left")
    cache = ROOT / "work_none" / f"oof18_{name}.npy"
    if cache.exists():
        o = np.load(cache)
    else:
        feats = [f for f in feature_list(tr) if f != "_true_chunk"]
        o = lgb_oof(tr, feats, P, init_col="ths_pcond")[0]; np.save(cache, o)
    return tr.select(*KEY).with_columns(pl.Series(name, o))


seg = seg_oof(ROOT / "work_none" / "train_seg.parquet", "seg")
cau = seg_oof(ROOT / "work_none" / "train_seg_causal.parquet", "cau")
trc = prepare(pl.read_parquet(ROOT / "work_none" / "train_clean.parquet")).select(*KEY)
cl = trc.with_columns(*[pl.Series(n, np.load(ROOT / "work_none" / f"clean_oof_{f}.npy"))
                        for n, f in (("tabm", "tabm"), ("realmlp", "realmlp"), ("gru", "gru_hybrid"))])
df = idx.join(seg, on=KEY).join(cau, on=KEY).join(cl, on=KEY).filter(pl.col("T") >= EVAL_FROM).sort("T", "uid")
M = ["idx", "seg", "cau", "tabm", "realmlp", "gru"]
print("validation rows", df.height)

T, y, w = df["T"].to_numpy(), df["y"].to_numpy(), weights(df)
cut = [np.where(T == t)[0] for t in np.unique(T)]
R = {m: np.zeros(df.height) for m in M}
for ix in cut:
    for m in M:
        R[m][ix] = rankdata(df[m].to_numpy()[ix]) / len(ix)


def score(s):
    shares, curves = [], []
    for ix in cut:
        o = np.argsort(-s[ix]); yy, ww = y[ix][o], w[ix][o]
        tpr = np.cumsum(ww * (yy == 1)) / (ww * (yy == 1)).sum()
        fpr = np.cumsum(ww * (yy == 0)) / (ww * (yy == 0)).sum()
        cs = np.cumsum(ww) / ww.sum(); ba = 0.5 * (tpr + 1 - fpr)
        shares.append(cs[np.argmax(ba)]); curves.append((cs, ba))
    sh = float(np.median(shares))
    fixed = np.mean([ba[min(np.searchsorted(cs, sh), len(ba) - 1)] for cs, ba in curves])
    return fixed, sh


def blend(wd):
    return sum(wd[m] * R[m] for m in M if wd[m] > 0)


for m in M:
    print(f"{m:8s} alone: bal.acc {score(R[m])[0]:.4f}")

# coordinate search over non-negative weights
best = {m: 0.0 for m in M}; best["seg"] = 1.0
bs = score(blend(best))[0]
grid = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
for it in range(3):
    for m in M:
        for g in grid:
            cand = {**best, m: g}
            if sum(cand.values()) == 0:
                continue
            s = score(blend(cand))[0]
            if s > bs + 1e-5:
                bs, best = s, cand
    print(f"pass {it}: {bs:.4f} weights {best}")

# index-free only search
best_nf = {m: 0.0 for m in M}; best_nf["seg"] = 1.0
bnf = score(blend(best_nf))[0]
for it in range(3):
    for m in M[1:]:
        for g in grid:
            cand = {**best_nf, m: g}
            if sum(cand.values()) == 0:
                continue
            s = score(blend(cand))[0]
            if s > bnf + 1e-5:
                bnf, best_nf = s, cand
print(f"index-free best: {bnf:.4f} weights {best_nf}")


# ---- test --------------------------------------------------------------------------------------------------------
def test_blend(wd, share, name):
    ex = pl.read_csv(ROOT / "example_submission.csv").select("id")
    tp = {}
    for m, f in (("idx", "index_combo/index_combo_prob.csv"), ("seg", "noindex/noindex_segments_prob.csv"),
                 ("cau", "noindex_causal/noindex_causal_prob.csv")):
        tp[m] = pl.read_csv(ROOT / "submissions" / f).rename({"target": m})
    tec = prepare(pl.read_parquet(ROOT / "work_none" / "test_clean.parquet")).sort("uid").select(pl.col("uid").alias("id"))
    for m, f in (("tabm", "tabm"), ("realmlp", "realmlp"), ("gru", "gru_hybrid")):
        tp[m] = tec.with_columns(pl.Series(m, np.load(ROOT / "work_none" / f"clean_test_{f}.npy")))
    t = tp["seg"]
    for m in M:
        if m != "seg":
            t = t.join(tp[m], on="id")
    s = sum(wd[m] * rankdata(t[m].to_numpy()) / t.height for m in M if wd[m] > 0)
    lab = pl.DataFrame({"id": t["id"], "target": (s >= np.quantile(s, 1 - share)).astype(np.int64)})
    sub = ex.join(lab, on="id", how="left", maintain_order="left").with_columns(pl.col("target").fill_null(0))
    assert sub.height == 2904 and sub["id"].n_unique() == 2904 and set(sub["target"].unique()) <= {0, 1}
    out = ROOT / "submissions" / "multi_blend"; out.mkdir(parents=True, exist_ok=True)
    sub.write_csv(out / f"{name}.csv")
    old = pl.read_csv(ROOT / "submissions/noindex/noindex_segments_balacc.csv").join(sub, on="id", suffix="_n")
    print(f"{name}: test rows joined {t.height}, flagged {sub['target'].sum()}, "
          f"changed vs 0.72156 file {(old['target'] != old['target_n']).sum()}")


test_blend(best, score(blend(best))[1], "blend_all")
test_blend(best_nf, score(blend(best_nf))[1], "blend_noindex")
