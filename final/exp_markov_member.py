"""Partner's idea, index-free: blend theory models that use DIFFERENT run assignments.

Markov-only run posteriors (behaviour mixture, fitted forward in time exactly as in build.py) are aligned to our
session-id run labels, then the theory model is evaluated with them (soft and hard). The per-run churn / activity
probabilities pc_k, pa_k are the same as in the build; only the run weights change.
Outputs work_final/markov_by_cutoff.parquet and members oof_mk_s / oof_mk_h (+ test_*).
"""
import sys

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

from data import ROOT, WORK, base_tables

sys.path.insert(0, str(ROOT / "experiments"))
import segments3 as sg3  # noqa: E402
from dataset import default_cutoffs  # noqa: E402
from features import TEST_CUTOFF, add_transitions  # noqa: E402
from runs import K  # noqa: E402


def markov_by_cutoff():
    p = WORK / "markov_by_cutoff.parquet"
    if p.exists():
        return pl.read_parquet(p)
    ev, us = base_tables()
    ev = add_transitions(ev)
    uids_all = us["uid"].sort().to_numpy()
    C = sg3.Counter(ev, uids_all)
    rb = pl.read_parquet(WORK / "runs_by_cutoff.parquet")
    init, out = None, []
    for T in default_cutoffs() + [TEST_CUTOFF + 1]:
        X = C.matrix(T)
        pi, lth = sg3.fit(X, K=K, init=init, iters=300 if init is None else 150)
        init = (pi, lth)
        mk = sg3.posteriors(X, pi, lth)
        has = X.sum(1) > 0
        d = pl.DataFrame({"uid": uids_all[has], **{f"m{k}": mk[has][:, k] for k in range(K)}})
        d = d.join(rb.filter(pl.col("T") == T).select("uid", "run", "has_pts"), on="uid", how="inner")
        sure = d.filter(pl.col("has_pts"))
        M = sure.select([f"m{k}" for k in range(K)]).to_numpy()
        conf = np.stack([M[sure["run"].to_numpy() == k].sum(0) for k in range(K)])   # conf[run, component]
        ri, ci = linear_sum_assignment(-conf)
        Mall = d.select([f"m{k}" for k in range(K)]).to_numpy()[:, ci[np.argsort(ri)]]
        out.append(pl.DataFrame({"uid": d["uid"], "T": np.full(d.height, T), **{f"p_mk{k}": Mall[:, k] for k in range(K)}}))
        print(f"T={T}: markov vs id-run agreement {(Mall.argmax(1) == d['run'].to_numpy()).mean():.4f}", flush=True)
    res = pl.concat(out)
    res.write_parquet(p)
    return res


def members():
    mk = markov_by_cutoff()
    cols = ["uid", "T", "active_fut"] + [f"pc_k{k}" for k in range(K)] + [f"pa_k{k}" for k in range(K)]
    tr = pl.read_parquet(WORK / "train.parquet", columns=cols).filter(pl.col("active_fut") == 1)
    assert (np.load(WORK / "oof_rowkey_uid.npy") == tr["uid"].to_numpy()).all()
    te = pl.read_parquet(WORK / "cut.parquet", columns=["uid", "is_test"] + cols[3:]).filter(pl.col("is_test") == 1)
    te = te.sort("uid").with_columns(pl.lit(TEST_CUTOFF + 1).alias("T"))
    for name, df in (("oof", tr), ("test", te)):
        d = df.join(mk, on=["uid", "T"], how="left", maintain_order="left")
        P = d.select([f"p_mk{k}" for k in range(K)]).fill_null(1.0 / K).to_numpy()
        PC = d.select([f"pc_k{k}" for k in range(K)]).to_numpy()
        PA = np.maximum(d.select([f"pa_k{k}" for k in range(K)]).to_numpy(), PC + 1e-12)
        soft = (P * PC).sum(1) / (P * PA).sum(1)
        h = P.argmax(1); i = np.arange(len(h))
        hard = PC[i, h] / PA[i, h]
        np.save(WORK / f"{name}_mk_s.npy", soft)
        np.save(WORK / f"{name}_mk_h.npy", hard)
    print("members saved")


if __name__ == "__main__":
    members()
