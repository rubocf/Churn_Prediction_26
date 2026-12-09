"""Index-based pipeline (true chunk) + the behavioural Markov-segment features of the index-free model.

Joins work/train_v5 (true chunk, index theory model th_*) with the extra columns of work_none/train_seg
(segment posteriors, soft-segment theory ths_*), then compares models on the same validation as evalkit.
"""
import numpy as np
import polars as pl
from evalkit import ROOT, report
from modeling import prepare, feature_list
from cv import lgb_oof


def load_combo():
    out = {}
    for split in ("train", "test"):
        v5 = pl.read_parquet(ROOT / "work" / f"{split}_v5.parquet")
        seg = pl.read_parquet(ROOT / "work_none" / f"{split}_seg.parquet")
        extra = [c for c in seg.columns if c not in v5.columns]
        key = ["uid", "T"] if "T" in v5.columns else ["uid"]
        df = v5.join(seg.select(key + extra), on=key, how="left", maintain_order="left")
        df = prepare(df).with_columns(pl.col("chunk").alias("_true_chunk"))
        out[split] = df
    return out["train"], out["test"]


if __name__ == "__main__":
    tr, te = load_combo()
    print(tr.shape, te.shape, "null seg:", tr["seg_p0"].null_count())
    report("index theory th_pcond", tr, tr["th_pcond"].to_numpy())
    report("noindex soft theory ths_pcond", tr, tr["ths_pcond"].to_numpy())
    P_REG = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_child_samples=500, feature_fraction=0.7,
                 bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=-1, seed=0)
    seg_cols = [c for c in tr.columns if c.startswith(("seg", "ths"))]
    base = [f for f in feature_list(tr) if f != "_true_chunk" and f not in seg_cols]
    full = [f for f in feature_list(tr) if f != "_true_chunk"]
    res = {}
    for name, feats in (("v5 feats", base), ("v5 + segment feats", full)):
        oof, it = lgb_oof(tr, feats, P_REG, init_col="th_pcond")
        report(f"LGBM boosted from index theory, {name}", tr, oof); res[name] = oof
        print("   iters", it)
    np.save(ROOT / "work" / "oof_combo_boost.npy", res["v5 + segment feats"])
