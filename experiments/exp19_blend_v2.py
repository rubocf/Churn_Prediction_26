"""Blend v2: exp18 members + the two closed-form theory models, wider/finer weight search, and an honesty check
(weights fitted on half of the validation cutoffs, scored on the other half).

Members: idx, seg, cau, tabm, gru (as exp18) + th (index theory, per-chunk test mapping) + ths (soft-segment theory).
Output: submissions/multi_blend/blend_v2.csv
"""
import numpy as np
import polars as pl
from scipy.stats import rankdata

from evalkit import ROOT, weights
from modeling import prepare
from cv import to_test_prob, EVAL_FROM
from exp13_index_combo import load_combo

KEY = ["uid", "T"]
tri, _ = load_combo()
idx = tri.select(*KEY, "y", "_true_chunk").with_columns(
    pl.Series("idx", to_test_prob(np.load(ROOT / "work" / "oof_combo_boost.npy"), tri["chunk"].to_numpy())),
    pl.Series("th", to_test_prob(tri["th_pcond"].to_numpy(), tri["chunk"].to_numpy())),
    pl.Series("ths", tri["ths_pcond"].to_numpy()))
trs = prepare(pl.read_parquet(ROOT / "work_none" / "train_seg.parquet")).select(*KEY)
trc_ = prepare(pl.read_parquet(ROOT / "work_none" / "train_seg_causal.parquet")).select(*KEY)
seg = trs.with_columns(pl.Series("seg", np.load(ROOT / "work_none" / "oof18_seg.npy")))
cau = trc_.with_columns(pl.Series("cau", np.load(ROOT / "work_none" / "oof18_cau.npy")))
trc = prepare(pl.read_parquet(ROOT / "work_none" / "train_clean.parquet")).select(*KEY)
cl = trc.with_columns(pl.Series("tabm", np.load(ROOT / "work_none" / "clean_oof_tabm.npy")),
                      pl.Series("gru", np.load(ROOT / "work_none" / "clean_oof_gru_hybrid.npy")))
df = idx.join(seg, on=KEY).join(cau, on=KEY).join(cl, on=KEY).filter(pl.col("T") >= EVAL_FROM).sort("T", "uid")
M = ["idx", "seg", "cau", "tabm", "gru", "th", "ths"]

T, y, w = df["T"].to_numpy(), df["y"].to_numpy(), weights(df)
ts = np.unique(T)
cut = [np.where(T == t)[0] for t in ts]
R = {m: np.zeros(df.height) for m in M}
for ix in cut:
    for m in M:
        R[m][ix] = rankdata(df[m].to_numpy()[ix]) / len(ix)


def score(s, which=None):
    use = range(len(cut)) if which is None else which
    shares, curves = [], []
    for i in use:
        ix = cut[i]
        o = np.argsort(-s[ix]); yy, ww = y[ix][o], w[ix][o]
        tpr = np.cumsum(ww * (yy == 1)) / (ww * (yy == 1)).sum()
        fpr = np.cumsum(ww * (yy == 0)) / (ww * (yy == 0)).sum()
        cs = np.cumsum(ww) / ww.sum(); ba = 0.5 * (tpr + 1 - fpr)
        shares.append(cs[np.argmax(ba)]); curves.append((cs, ba))
    sh = float(np.median(shares))
    return float(np.mean([ba[min(np.searchsorted(cs, sh), len(ba) - 1)] for cs, ba in curves])), sh


def blend(wd):
    return sum(wd[m] * R[m] for m in M if wd[m] > 0)


GRID = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]


def search(members, which=None, start=None):
    best = start or {m: (1.0 if m == "idx" else 0.0) for m in M}
    if all(best[m] == 0 for m in members):
        best = {**best, members[0]: 1.0}
    bs = score(blend(best), which)[0]
    for _ in range(4):
        improved = False
        for m in members:
            for g in GRID:
                cand = {**best, m: g}
                if sum(cand[k] for k in members) == 0:
                    continue
                s = score(blend(cand), which)[0]
                if s > bs + 1e-5:
                    bs, best, improved = s, cand, True
        if not improved:
            break
    return best, bs


for m in M:
    print(f"{m:5s} alone {score(R[m])[0]:.4f}")
print("exp18 blend (2 idx + 0.5 seg):", round(score(2 * R["idx"] + 0.5 * R["seg"])[0], 4))

# honesty check: fit on even cutoffs, score on odd, and vice versa
ev, od = list(range(0, len(cut), 2)), list(range(1, len(cut), 2))
for name, a, b in (("fit even -> odd", ev, od), ("fit odd -> even", od, ev)):
    wd, _ = search(M, a)
    print(f"{name}: held-out {score(blend(wd), b)[0]:.4f} vs idx alone {score(R['idx'], b)[0]:.4f} "
          f"vs exp18 {score(2 * R['idx'] + 0.5 * R['seg'], b)[0]:.4f} | w {{{', '.join(f'{k}:{v}' for k, v in wd.items() if v)}}}")

wd, bs = search(M)
sh = score(blend(wd))[1]
print(f"full fit: {bs:.4f}, share {sh:.3f}, weights {{{', '.join(f'{k}:{v}' for k, v in wd.items() if v)}}}")

# ---- test ----
tv5 = prepare(pl.read_parquet(ROOT / "work" / "test_v5.parquet")).select(pl.col("uid").alias("id"), "chunk", "th_pcond")
tsg = prepare(pl.read_parquet(ROOT / "work_none" / "test_seg.parquet")).select(pl.col("uid").alias("id"), "ths_pcond")
tec = prepare(pl.read_parquet(ROOT / "work_none" / "test_clean.parquet")).sort("uid").select(pl.col("uid").alias("id"))
t = (pl.read_csv(ROOT / "submissions/index_combo/index_combo_prob.csv").rename({"target": "idx"})
     .join(pl.read_csv(ROOT / "submissions/noindex/noindex_segments_prob.csv").rename({"target": "seg"}), on="id")
     .join(pl.read_csv(ROOT / "submissions/noindex_causal/noindex_causal_prob.csv").rename({"target": "cau"}), on="id")
     .join(tec.with_columns(pl.Series("tabm", np.load(ROOT / "work_none/clean_test_tabm.npy")),
                            pl.Series("gru", np.load(ROOT / "work_none/clean_test_gru_hybrid.npy"))), on="id")
     .join(tv5, on="id").join(tsg, on="id"))
t = t.with_columns(pl.Series("th", to_test_prob(t["th_pcond"].to_numpy(), t["chunk"].to_numpy())), pl.col("ths_pcond").alias("ths"))
s = sum(wd[m] * rankdata(t[m].to_numpy()) / t.height for m in M if wd[m] > 0)
lab = pl.DataFrame({"id": t["id"], "target": (s >= np.quantile(s, 1 - sh)).astype(np.int64)})
sub = pl.read_csv(ROOT / "example_submission.csv").select("id").join(lab, on="id", how="left", maintain_order="left")
sub = sub.with_columns(pl.col("target").fill_null(0))
assert sub.height == 2904 and sub["id"].n_unique() == 2904 and set(sub["target"].unique()) <= {0, 1}
sub.write_csv(ROOT / "submissions/multi_blend/blend_v2.csv")
old = pl.read_csv(ROOT / "submissions/multi_blend/blend_all.csv").join(sub, on="id", suffix="_n")
print(f"test rows {t.height}; flagged {sub['target'].sum()}; changed vs blend_all (0.72565): {(old['target'] != old['target_n']).sum()}")
