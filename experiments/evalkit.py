"""Shared evaluation for index-free experiments.

Models never see the index-derived chunk. The true chunk is loaded ONLY to weight pseudo test sets like the real
test set (non-churners weighted by the test sampling rate), so scores are comparable with the original pipeline.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CHUNK_SOURCE", "none")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from cv import EVAL_FROM, S0

SHARES = np.arange(0.15, 0.70, 0.005)


def load():
    from dataset import get_data
    from modeling import prepare
    tr, te = get_data(tag="v5")
    tr, te = prepare(tr), prepare(te)
    true = pl.read_parquet(ROOT / "work" / "users.parquet").select("uid", pl.col("chunk").alias("_true_chunk"))
    tr = tr.join(true, on="uid", how="left", maintain_order="left")
    te = te.join(true, on="uid", how="left", maintain_order="left")
    return tr, te


def weights(df):
    y = df["y"].to_numpy()
    return np.where(y == 1, 1.0, S0[df["_true_chunk"].to_numpy()])


def report(name, df, p, quiet=False):
    T, y, w = df["T"].to_numpy(), df["y"].to_numpy(), weights(df)
    a, aw, ba = [], [], []
    for t in np.unique(T[T >= EVAL_FROM]):
        m = T == t
        ps, ys, ws = p[m], y[m], w[m]
        a.append(roc_auc_score(ys, ps))
        aw.append(roc_auc_score(ys, ps, sample_weight=ws))
        order = np.argsort(-ps)
        cw_pos = np.cumsum((ws * (ys == 1))[order]) / (ws * (ys == 1)).sum()
        cw_neg = np.cumsum((ws * (ys == 0))[order]) / (ws * (ys == 0)).sum()
        ba.append(np.max(0.5 * (cw_pos + 1 - cw_neg)))
    res = dict(auc=np.mean(a), wauc=np.mean(aw), bacc=np.mean(ba))
    if not quiet:
        print(f"{name:52s} AUC {res['auc']:.4f} | test-like wAUC {res['wauc']:.4f} | best bal.acc {res['bacc']:.4f}", flush=True)
    return res
