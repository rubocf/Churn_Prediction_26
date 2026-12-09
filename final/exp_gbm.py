"""LightGBM boosted from the soft theory model (out-of-fold by user), evaluated with the test-like harness."""
import sys
import time

import numpy as np
import polars as pl

from data import ROOT, WORK
from evalh import evaluate, eval_weights, fit_s0, latest_runs, paired, q_from_r, q_soft
from runs import K

from cv import lgb_oof  # noqa: E402  (src)
from modeling import feature_list, prepare  # noqa: E402

P_REG = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_child_samples=500, feature_fraction=0.7,
             bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, n_jobs=-1, seed=0,
             deterministic=True, force_col_wise=True)
P_MID = dict(P_REG, learning_rate=0.02, num_leaves=15, min_child_samples=300, lambda_l2=20.0)


def main(which=("reg", "mid")):
    t0 = time.time()
    tr = pl.read_parquet(WORK / "train.parquet")
    cut = pl.read_parquet(WORK / "cut.parquet")
    s0, _ = fit_s0(cut, verbose=False)
    act = prepare(tr.filter(pl.col("active_fut") == 1))
    w = eval_weights(act, s0, latest_runs())
    P = act.select([f"p_run{k}" for k in range(K)]).to_numpy()
    PC = act.select([f"pc_k{k}" for k in range(K)]).to_numpy()
    PA = act.select([f"pa_k{k}" for k in range(K)]).to_numpy()
    base = evaluate(act, q_soft(P, PC, PA, s0), act["ths_pcond"].to_numpy(), w, "soft theory (base)")
    feats = [f for f in feature_list(act) if f not in ("has_pts",)]
    act = act.with_columns(pl.col("ths_pcond").clip(1e-6, 1 - 1e-6))
    out = {}
    for name in which:
        params = P_REG if name == "reg" else P_MID
        oof, iters = lgb_oof(act, feats, params, init_col="ths_pcond")
        q = q_from_r(oof, P, s0)
        out[name] = evaluate(act, q, oof, w, f"LightGBM[{name}] from soft theory, iters {iters}")
        for key in ("wauc", "ba_rule"):
            m, se = paired(out[name], base, key)
            print(f"   vs base [{key}]: {m:+.4f} ± {se:.4f}")
        np.save(WORK / f"oof_gbm_{name}.npy", oof)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("reg", "mid"))
