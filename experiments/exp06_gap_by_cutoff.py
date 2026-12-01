"""Per-cutoff best balanced accuracy: Ruben's index-chunk theory model vs our index-free model."""
import numpy as np, polars as pl
from evalkit import ROOT, report
from cv import EVAL_FROM
true = pl.read_parquet(ROOT / "work" / "users.parquet").select("uid", pl.col("chunk").alias("_true_chunk"))
ours = pl.read_parquet(ROOT / "work_none/train_seg.parquet").select("uid", "T", "y", "seg_conf").join(true, on="uid", how="left", maintain_order="left")
ours = ours.with_columns(pl.Series("p_ours", np.load(ROOT / "work_none/oof_seg_boost.npy")))
rub = pl.read_parquet(ROOT / "work/train_v5.parquet").select("uid", "T", pl.col("th_pcond").alias("p_rub"))
d = ours.join(rub, on=["uid", "T"], how="inner")
print("rows matched", d.height, "of", ours.height)
Ts = sorted(set(d["T"].to_list()))
for T in [t for t in Ts if t >= EVAL_FROM][::3] + [Ts[-1]]:
    s = d.filter(pl.col("T") == T)
    a = report("", s, s["p_rub"].to_numpy(), quiet=True); b = report("", s, s["p_ours"].to_numpy(), quiet=True)
    print(f"{pl.from_epoch(pl.Series([T]))[0].date()}  Ruben bal.acc {a['bacc']:.4f}  ours {b['bacc']:.4f}  gap {a['bacc']-b['bacc']:+.4f} | AUC gap {a['wauc']-b['wauc']:+.4f}")
