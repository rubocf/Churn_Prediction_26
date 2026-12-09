"""INDEX MODEL (uses __index_level_0__ via the true chunk): theory ensemble with the true runs.

Members idx_k{1,2,4}: theory model with prior strength x1/x2/x4, runs = index chunk (priors, chain parameters and
run weights). Compared with the index-free ensemble on the same harness.
"""
import numpy as np
import polars as pl

from data import WORK
from evalh import evaluate, eval_weights, fit_s0, latest_runs, paired, q_from_r
from exp_blend import load, logit, sig
from runs import K
from submit import ENSEMBLE
from theory2 import _true_runs, recompute

COLS = ["uid", "T", "y", "active_fut", "run", "paid_now", "th_N", "th_E", "dsl"]


def build_members():
    tr = pl.read_parquet(WORK / "train.parquet", columns=COLS)
    cut = pl.read_parquet(WORK / "cut.parquet", columns=[c for c in COLS if c not in ("T", "y", "active_fut")] + ["is_test"])
    cut = cut.with_columns(pl.lit(1542672001).alias("T"))
    tru = _true_runs()
    act = (tr["active_fut"] == 1).to_numpy()
    te = (cut["is_test"] == 1).to_numpy()
    order = np.argsort(cut["uid"].to_numpy()[te])
    rt_tr = tr.select("uid").join(tru, on="uid", how="left", maintain_order="left")["run"].to_numpy()
    rt_cu = cut.select("uid").join(tru, on="uid", how="left", maintain_order="left")["run"].to_numpy()
    for k_ in (1.0, 2.0, 4.0):
        name = f"idx_k{int(k_)}"
        PC, PA = recompute(tr, kappa=k_, run_source="true")
        i = np.arange(tr.height)
        np.save(WORK / f"oof_{name}.npy", (PC[i, rt_tr] / np.clip(PA[i, rt_tr], 1e-12, None))[act])
        PCc, PAc = recompute(cut, kappa=k_, run_source="true")
        j = np.arange(cut.height)
        rc = (PCc[j, rt_cu] / np.clip(PAc[j, rt_cu], 1e-12, None))[te][order]
        np.save(WORK / f"test_{name}.npy", rc)
        # P(churn) and P(active) for the s0 fit at the real cutoff (one-hot true runs)
        if k_ == 1.0:
            np.save(WORK / "cut_idx_pc.npy", PCc[j, rt_cu]); np.save(WORK / "cut_idx_pa.npy", PAc[j, rt_cu])
        print(name, "saved", flush=True)


def main():
    if not (WORK / "test_idx_k4.npy").exists():
        build_members()
    IDX = ["idx_k1", "idx_k2", "idx_k4"]
    tr, R = load(ENSEMBLE + IDX)
    s0, _ = fit_s0(pl.read_parquet(WORK / "cut.parquet"), n_boot=50, verbose=False)
    w = eval_weights(tr, s0, latest_runs())
    tru = tr.select("uid").join(_true_runs(), on="uid", how="left", maintain_order="left")["run"].to_numpy()
    P_free = tr.select([f"p_run{k}" for k in range(K)]).to_numpy()
    P_true = np.eye(K)[tru]
    Z = {n: logit(v) for n, v in R.items()}
    res = {}

    def ev(name, z, P):
        r = sig(z)
        res[name] = evaluate(tr, q_from_r(r, P, s0), r, w, name)
        if name != "ENS1 (index-free)":
            print("      vs ENS1: " + " | ".join(f"{k} {m:+.4f}±{se:.4f}" for k in ("wauc", "ba_best", "ba_rule")
                                               for m, se in [paired(res[name], res["ENS1 (index-free)"], k)]), flush=True)

    ens_free = np.mean([Z[n] for n in ENSEMBLE], 0)
    ens_idx = np.mean([Z[n] for n in IDX], 0)
    ev("ENS1 (index-free)", ens_free, P_free)
    for n in IDX:
        ev(n, Z[n], P_true)
    ev("ENS-IDX (k1,k2,k4, true runs)", ens_idx, P_true)
    ev("ENS-IDX + ENS1 (50/50)", 0.5 * ens_idx + 0.5 * ens_free, P_true)


if __name__ == "__main__":
    main()
