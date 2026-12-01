"""Theory model + LightGBM on the behavioural-segment dataset (no index)."""
import numpy as np
import polars as pl
from evalkit import ROOT, report
from modeling import prepare, feature_list
from cv import lgb_oof

true = pl.read_parquet(ROOT / "work" / "users.parquet").select("uid", pl.col("chunk").alias("_true_chunk"))
tr = prepare(pl.read_parquet(ROOT / "work_none" / "train_seg.parquet")).join(true, on="uid", how="left", maintain_order="left")
m = tr["T"].to_numpy() >= __import__("cv").EVAL_FROM
print("segment = true chunk on validation rows:", (tr["chunk"].to_numpy()[m] == tr["_true_chunk"].to_numpy()[m]).mean().round(3) if False else "")
report("theory model, hard segment", tr, tr["th_pcond"].to_numpy())
report("theory model, soft segment (posterior mix)", tr, tr["ths_pcond"].to_numpy())
report("theory model, soft segment + session-rate evidence", tr, tr["ths2_pcond"].to_numpy())
P = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=200, feature_fraction=0.5,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, n_jobs=-1, seed=0)
feats = [f for f in feature_list(tr) if f != "_true_chunk"]
oof, it = lgb_oof(tr, feats, P)
report(f"LGBM all {len(feats)} feats, segment-based", tr, oof)
P_REG = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_child_samples=500, feature_fraction=0.7,
             bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=-1, seed=0)
oof2, it2 = lgb_oof(tr, feats, P_REG, init_col="ths_pcond")
report("LGBM boosted from theory, segment-based", tr, oof2)
np.save(ROOT / "work_none" / "oof_seg_lgbm.npy", oof); np.save(ROOT / "work_none" / "oof_seg_boost.npy", oof2)
